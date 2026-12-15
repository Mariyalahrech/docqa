# Comment fonctionne docqa, étape par étape

Ce document explique la conception du projet simplement, du problème jusqu'au code.
Il sert aussi à préparer les questions d'entrevue sur le projet.

## 1. Le problème

Un modèle de langage comme Claude ne connaît pas tes notes de cours. Si tu lui poses une
question dessus, il répond avec ses connaissances générales, et il peut se tromper sans
le dire. On ne peut pas non plus lui envoyer 500 pages à chaque question : c'est lent et cher.

## 2. L'idée du RAG

RAG veut dire *Retrieval-Augmented Generation*, « génération augmentée par la recherche ».
Au lieu de tout envoyer, on fait comme un étudiant à un examen à livre ouvert :

1. **Chercher** les quelques passages qui parlent de la question (*retrieval*).
2. **Lire** seulement ces passages et **répondre** à partir d'eux (*generation*).

Le modèle répond donc avec tes documents sous les yeux, et peut dire d'où vient chaque information.

## 3. Le pipeline, une étape à la fois

### Étape 1 : lire les documents (`loader.py`)

On parcourt le dossier et on transforme chaque fichier en texte. Pour un PDF, on garde
une entrée par page (avec la bibliothèque `pypdf`), pour pouvoir citer « cours3.pdf, p. 12 ».
Un fichier Markdown ou texte compte comme une seule page.

**Choix :** une petite classe `Page(source, page, text)`. Le reste du programme ne sait pas
si le texte venait d'un PDF ou d'un `.md` : ajouter un format (Word, HTML) ne touche que ce fichier.

### Étape 2 : découper en passages (`chunker.py`)

Une page entière est trop longue pour être un bon résultat de recherche : la réponse serait
noyée dans le reste. On coupe donc chaque page en passages d'environ 800 caractères
(un ou deux paragraphes), sans couper au milieu d'un mot.

**Le chevauchement :** deux passages voisins partagent environ 150 caractères. Si une idée
tombe pile à la frontière, elle se retrouve entière dans au moins un des deux.

**Compromis :** des passages trop petits perdent le contexte ; trop gros, la recherche devient
floue et on envoie plus de texte (donc plus cher) au modèle. Les deux valeurs sont réglables.

### Étape 3 : chercher les bons passages (`retriever.py`)

On utilise **TF-IDF** :

- **TF** (*term frequency*) : un mot qui revient souvent dans un passage est important pour ce passage.
- **IDF** (*inverse document frequency*) : un mot présent partout (« le », « est ») n'aide pas à
  distinguer les passages, donc il compte moins.

Chaque passage devient un vecteur de nombres (un poids par mot). La question aussi.
On compare la question à chaque passage avec la **similarité cosinus** (à quel point les deux
vecteurs pointent dans la même direction) et on garde les `k` meilleurs (5 par défaut).

Petits détails utiles : on enlève les accents (« écrire » = « ecrire ») et on compte aussi les
paires de mots (« table de », « de hachage ») pour mieux reconnaître les expressions.

**Pourquoi TF-IDF et pas des embeddings ?** C'est gratuit, instantané, sans GPU et sans
service externe, et ça marche bien quand la question reprend le vocabulaire du cours.
La limite : TF-IDF compare des mots, pas des sens. C'est la première amélioration à proposer
en entrevue (recherche par embeddings, ou hybride TF-IDF + embeddings).

**Sauvegarde :** la commande `index` enregistre les passages dans `.docqa/index.json`.
Recalculer TF-IDF au chargement prend moins d'une seconde, donc on ne sauvegarde pas la matrice.

### Étape 4 : générer la réponse avec sources (`answer.py`)

On envoie au modèle de langage les passages trouvés, puis la question. Deux moteurs au choix :

**Ollama (par défaut, gratuit).** Ollama fait tourner un modèle open source (Llama 3.2 par défaut)
directement sur ton ordinateur : pas de compte, pas de frais, et tes documents ne quittent pas
ta machine. On numérote les passages `[1]`, `[2]`... et on demande au modèle d'écrire le numéro du
passage après chaque phrase. Ensuite, le programme **vérifie** ces numéros : il retire ceux qui ne
correspondent à aucun passage (un petit modèle peut en inventer), fusionne les doublons
(deux passages de la même page) et renumérote les sources dans l'ordre où elles apparaissent.
`temperature: 0` rend les réponses stables : le modèle choisit toujours les mots les plus probables
au lieu d'improviser.

**Claude (API payante, `--llm claude`).** Chaque passage est envoyé comme un bloc `search_result`,
avec les citations activées. Claude renvoie sa réponse découpée en morceaux, et chaque morceau
indique quel passage le justifie. Ces citations sont produites par l'API elle-même : elles pointent
toujours vers un passage réellement envoyé. Réglages : `effort: low` (des questions-réponses
n'ont pas besoin d'un long raisonnement) et un modèle de repli si un filtre de sécurité refuse la requête.

**Pourquoi deux moteurs ?** Le reste du programme (lecture, découpage, recherche) ne change pas :
seule la fonction `ask` choisit le moteur. C'est un bon exemple de conception modulaire à expliquer
en entrevue, avec le compromis : local = gratuit et privé, mais moins précis ; API = meilleure qualité,
mais payant et les documents sont envoyés à un service externe.

Dans les deux cas, le *prompt système* demande de répondre seulement à partir des documents, et de
dire clairement quand la réponse n'y est pas. C'est la principale protection contre les « hallucinations ».

### Étape 5 : l'interface (`cli.py`)

Quatre commandes avec `argparse` : `index`, `search`, `ask`, `chat`. La commande `search`
montre ce que la recherche a trouvé sans appeler l'API : c'est l'outil pour déboguer
(si la réponse est mauvaise, est-ce la recherche ou la génération ?). L'option `--llm` choisit le moteur.
Les erreurs connues (index absent, Ollama non lancé, modèle non téléchargé, clé d'API invalide) donnent un message clair au lieu d'une trace Python.

## 4. Les tests (`tests/`)

- `test_chunker.py` : la taille des passages, le chevauchement, aucun mot perdu.
- `test_retriever.py` : la recherche trouve le bon passage dans les exemples, même sans accents,
  et rien pour une question sans rapport.
- `test_answer.py` : on remplace Ollama et l'API par un **faux client** qui enregistre ce qu'on lui envoie.
  On vérifie le format envoyé et la numérotation des sources (y compris le retrait des numéros inventés), sans réseau ni coût.

Séparer la recherche (testable localement) de la génération (appel externe) rend le projet
facile à tester : c'est un bon point à mentionner en entrevue.

## 5. Questions probables en entrevue

- **Pourquoi pas juste envoyer tout le PDF au modèle ?** Coût et vitesse à chaque question,
  et ça ne passe pas à l'échelle sur des centaines de documents.
- **Comment sais-tu que les réponses sont bonnes ?** Les citations permettent de vérifier ;
  la prochaine étape serait un jeu de questions avec réponses attendues pour mesurer la qualité.
- **Qu'est-ce que tu améliorerais ?** Embeddings ou recherche hybride, OCR pour les PDF scannés,
  interface web, mémoire de la conversation.
