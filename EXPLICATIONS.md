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

**Découper selon les titres (Markdown).** Avant de couper à 800 caractères, on coupe un fichier
Markdown à chaque titre (`#`, `##`...). Deux avantages : un passage ne mélange plus deux sujets
(la fin des « arbres binaires » avec le début des « tas »), et chaque passage retient le titre de
sa section. La citation devient « structures-de-donnees.md › Tas binaires » au lieu du seul nom
de fichier : on sait où regarder. Le titre est aussi ajouté devant le texte **pour la recherche**
(`search_text`) : il donne du contexte au passage (« Tri rapide. Le pivot... »).

### Étape 3 : chercher les bons passages (`retriever.py`)

Le programme sait chercher de trois façons, et les combine.

**a) TF-IDF : comparer les mots.**

- **TF** (*term frequency*) : un mot qui revient souvent dans un passage est important pour ce passage.
- **IDF** (*inverse document frequency*) : un mot présent partout (« le », « est ») n'aide pas à
  distinguer les passages, donc il compte moins.

Chaque passage devient un vecteur de nombres (un poids par mot). La question aussi. On compare la
question à chaque passage avec la **similarité cosinus** (à quel point les deux vecteurs pointent dans
la même direction). On enlève les accents (« écrire » = « ecrire ») et on compte aussi les paires de
mots (« table de », « de hachage ») pour mieux reconnaître les expressions.
Limite : TF-IDF compare des mots, pas des sens. « automobile » ne trouve pas « voiture ».

**b) Embeddings : comparer le sens.** Un *embedding* est un vecteur (ici 768 nombres) qu'un modèle
d'IA calcule pour un texte, de façon que deux textes de sens proche aient des vecteurs proches, même
sans mot en commun. On calcule l'embedding de chaque passage une seule fois, à l'indexation, avec le
modèle `embeddinggemma` dans Ollama, et on le sauvegarde. À chaque question, on calcule seulement
l'embedding de la question, puis la similarité cosinus avec tous les passages.
Astuce : on « normalise » les vecteurs (longueur 1) à l'avance ; la similarité cosinus devient alors
un simple produit scalaire, très rapide avec numpy.
Limite : les embeddings sont parfois moins précis sur un terme technique exact (« LEFT JOIN », « O(n) »).

**c) Hybride : le meilleur des deux.** Les deux méthodes donnent chacune un classement des passages.
On les fusionne avec la **fusion des rangs réciproques** (RRF, *Reciprocal Rank Fusion*) : chaque
passage reçoit `1 / (60 + son rang)` dans chaque classement, et on additionne. Un passage bien classé
par les deux méthodes passe devant un passage classé premier par une seule. On utilise les **rangs**
plutôt que les scores, parce que les scores des deux méthodes ne sont pas sur la même échelle.
La constante 60 est la valeur habituelle : elle évite qu'une seule première place écrase tout.

On garde ensuite les `k` meilleurs passages (5 par défaut). L'étape 6 mesure si l'hybride aide vraiment.

**Sauvegarde :** la commande `index` enregistre les passages dans `.docqa/index.json` et les
embeddings dans `.docqa/index.npy` (format binaire de numpy). TF-IDF se recalcule au chargement en
moins d'une seconde, donc on ne le sauvegarde pas.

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

**Détecter les inventions (score d'appui).** Un petit modèle peut inventer une réponse et
quand même citer un passage, par exemple à la question « c'est quoi un fork », alors que le mot
n'apparaît nulle part dans les notes. Pour le repérer, `support_score` mesure la part des mots de
la réponse qu'on retrouve dans les passages envoyés. Les mots sont simplifiés pour que
« insertion » et « insérer » correspondent : minuscules, sans accents, réduits à leurs
5 premières lettres (une version très simple du *stemming*), sans les petits mots (« les », « dans »).
Le seuil de 40 % a été choisi en essayant 12 questions dont la réponse est dans les notes
(scores de 50 à 100 %) et 5 questions hors sujet (« fork » : 20 %). Sous le seuil, l'interface
affiche un avertissement. Limite honnête : on compare des mots, pas des sens ; c'est une alerte,
pas une preuve.

### Étape 5 : la ligne de commande (`cli.py`)

Cinq commandes avec `argparse` : `index`, `search`, `ask`, `chat` et `eval`. La commande `search`
montre ce que la recherche a trouvé sans appeler l'API : c'est l'outil pour déboguer
(si la réponse est mauvaise, est-ce la recherche ou la génération ?). L'option `--llm` choisit le moteur, et `--mode` la méthode de recherche.
Les erreurs connues (index absent, Ollama non lancé, modèle non téléchargé, clé d'API invalide) donnent un message clair au lieu d'une trace Python.

### Étape 6 : mesurer la qualité (`evaluate.py`, `eval/questions.jsonl`)

Dire « la recherche hybride est meilleure » ne vaut rien sans mesure. On a donc écrit à la main
35 questions sur les notes d'exemple. Pour chacune, on note le fichier qui contient la réponse et un
extrait de cette réponse. Un passage retrouvé est **pertinent** s'il vient de ce fichier et contient
l'extrait. Certaines questions reprennent les mots du cours (« lexicale »), d'autres les reformulent
(« paraphrase » : « relier toutes les villes avec le moins de câble » pour l'arbre couvrant minimum).

Trois mesures, classiques en recherche d'information :

- **hit@1** : la part des questions où le premier passage est le bon ;
- **hit@k** : la part des questions où le bon passage est dans les k premiers (ceux qu'on envoie au modèle) ;
- **MRR** (*mean reciprocal rank*) : la moyenne de 1 / (rang du bon passage). 1 si toujours premier,
  0,5 si toujours deuxième, 0 s'il n'est jamais trouvé.

Résultats (hit@1 / hit@5 / MRR, k = 5) : TF-IDF 83 % / 94 % / 0,87 ; embeddings seuls
91 % / 100 % / 0,94 ; hybride 86 % / 100 % / 0,93.

**Ce que l'évaluation nous a appris.** Avant le découpage selon les titres, l'hybride était le
meilleur partout (embeddings seuls : 77 % en 1re position). Après, les passages sont plus « purs »,
et les embeddings seuls sont devenus légèrement meilleurs en 1re position. Sans la mesure, on ne
l'aurait jamais vu. On garde l'hybride par défaut : la différence est de 2 questions sur 35
(une question vaut environ 3 %), et la recherche par mots reste plus fiable sur les termes exacts
(`LEFT JOIN`, `O(n)`). C'est une très bonne histoire pour une entrevue : « j'ai mesuré, j'ai été
surpris, voici comment j'ai décidé ». Prochaine étape : un jeu de questions plus grand.

### Étape 7 : l'interface web (`app.py`)

Streamlit transforme un script Python en page web : chaque élément (`st.file_uploader`,
`st.chat_input`...) devient un contrôle. À chaque interaction, Streamlit **relance tout le script**
du début. Trois conséquences dans le code :

- **Le cache.** Pour ne pas recalculer l'index à chaque question, `build_index` est décorée de
  `@st.cache_resource` : si les fichiers et les réglages n'ont pas changé, l'index déjà construit
  est réutilisé.
- **La mémoire de la conversation.** Les variables normales disparaissent à chaque relance ;
  l'historique est donc gardé dans `st.session_state`, un dictionnaire qui survit aux relances.
  Chaque message est réaffiché avec `st.chat_message` (bulles de conversation).
- **Un emplacement fixe pour l'accueil.** Streamlit associe les éléments par position ; sans
  `st.empty()` pour le texte d'accueil, d'anciens éléments apparaissaient décalés pendant
  qu'une réponse s'écrivait.

**Réponse en direct (streaming).** Au lieu d'attendre la réponse complète (10 secondes avec un
petit modèle local), `stream_answer` dans `answer.py` est un **générateur** : il produit le texte
morceau par morceau (`yield`), et l'interface l'affiche au fur et à mesure. Le dernier élément
produit est la réponse finale, avec les citations vérifiées et renumérotées, qui remplace le texte
provisoire. La ligne de commande utilise le même générateur et garde seulement la fin :
une seule logique pour les deux interfaces.

**Cartes de sources.** Pour chaque source citée, une carte montre le fichier (et la page) et la
phrase du passage qui partage le plus de mots avec la question et la réponse : on voit tout de
suite d'où vient l'information, sans lire tout le passage.

Les fichiers déposés sont écrits dans un dossier temporaire, puis passent par le même
`load_folder` que la ligne de commande : le cœur du programme est partagé, seule l'interface change.
La commande `docqa-web` lance Streamlit avec quelques options (thème, sans bouton « Deploy »).

### Étape 8 : les questions de suivi (`rewrite_question` dans `answer.py`)

**Le problème.** Dans une conversation, on demande « Comment fonctionne le tri rapide ? », puis
« Et comment éviter son pire cas ? ». La deuxième question, seule, ne contient pas « tri rapide » :
la recherche ne sait pas de quoi on parle et peut ramener le mauvais passage.

**Trois idées, mesurées.** On a écrit un deuxième jeu d'évaluation (`eval/suivis.jsonl`) : 20 questions
de suivi et 10 questions qui changent de sujet, chacune avec les questions d'avant.
1. *Question seule* : la référence. Suivis bien classés : 85 %.
2. *Coller les questions précédentes devant* : 100 % sur les suivis, mais quand on change de sujet,
   l'ancien sujet pollue la recherche (80 %, et 40 % avec les embeddings seuls).
3. *Demander au modèle de réécrire la question* pour qu'elle se comprenne seule : « Comment éviter le
   pire cas du tri rapide ? ». 90 % sur les suivis, et aucune perte quand on change de sujet. C'est
   le choix par défaut, car changer de sujet est fréquent dans une vraie conversation.

**Ce que les essais ont appris** (et qu'on peut raconter en entrevue) :
- avec des exemples dans la consigne (*few-shot*), le petit modèle mélangeait les sujets ;
- en lui donnant aussi les réponses précédentes, il recopiait des morceaux de réponse dans la question ;
- en présentant l'historique comme une « conversation », il recopiait souvent la question sans la
  changer. La consigne finale est courte : « Question précédente : … / Question de suivi : … ».

On ne garde que les 3 dernières questions, et sans historique le modèle n'est pas appelé du tout.
Dans l'interface, la question comprise s'affiche sous la tienne quand elle a été réécrite.

### Étape 9 : les tests automatiques (`.github/workflows/tests.yml`)

GitHub Actions lit ce fichier et, à chaque `git push`, démarre des machines virtuelles qui installent
le projet et lancent `pytest`. On teste 4 combinaisons (Linux et Windows, Python 3.10 et 3.13) : un bogue
propre à Windows ou à une version de Python serait vu tout de suite. Le badge vert en haut du README
montre que les tests passent.

## 4. Les tests (`tests/`)

- `test_chunker.py` : la taille des passages, le chevauchement, aucun mot perdu, le découpage selon
  les titres Markdown (et pas dans les fichiers texte).
- `test_retriever.py` : la recherche TF-IDF trouve le bon passage ; avec un **faux modèle
  d'embeddings** (un axe par sujet), on vérifie que la recherche par le sens trouve un synonyme que
  TF-IDF rate, que la fusion RRF favorise l'accord entre les deux classements, et que les embeddings
  sont bien sauvegardés puis rechargés.
- `test_evaluate.py` : le calcul de hit@1, hit@k et MRR sur un petit cas calculé à la main, et
  l'évaluation d'une question de suivi avec une requête modifiée.
- `test_answer.py` : on remplace Ollama et l'API par un **faux client** qui enregistre ce qu'on lui
  envoie. On vérifie le format envoyé, le streaming, la numérotation des sources (y compris le retrait des
  numéros inventés) le score d'appui (haut pour une réponse tirée des passages, bas pour une
  réponse inventée) et la réécriture des questions de suivi, sans réseau ni coût.

Séparer la recherche (testable localement) de la génération (appel à un modèle) et injecter les
dépendances (le client, le modèle d'embeddings) rend le projet facile à tester : c'est un bon point
à mentionner en entrevue.

## 5. Questions probables en entrevue

- **Pourquoi pas juste envoyer tout le PDF au modèle ?** Coût et vitesse à chaque question, et ça ne
  passe pas à l'échelle sur des centaines de documents. Un petit modèle local a aussi une fenêtre de
  contexte limitée.
- **Pourquoi une recherche hybride ?** TF-IDF est précis sur les termes exacts, les embeddings
  comprennent les reformulations. L'évaluation montre que la combinaison fait mieux que chacune seule.
- **Comment gères-tu les questions de suivi ?** On réécrit la question avec le modèle avant la
  recherche. J'ai comparé trois stratégies sur 30 questions : coller l'historique était meilleur sur
  les suivis mais cassait les changements de sujet, la réécriture est le meilleur compromis.
- **Comment sais-tu que ça marche ?** Les 35 tests vérifient chaque module, l'évaluation chiffre la
  recherche, et les citations permettent de vérifier chaque réponse à la main.
- **Pourquoi Ollama et Claude ?** Local : gratuit et privé, mais moins précis. API : meilleure
  qualité, mais payante et les documents sortent de la machine. Le reste du code ne change pas.
- **Qu'est-ce que tu améliorerais ?** Un jeu d'évaluation plus grand et l'évaluation des réponses
  elles-mêmes, l'OCR pour les PDF scannés, le reclassement des passages (*reranking*), un plus gros modèle pour la réécriture.
