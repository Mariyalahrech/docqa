# docqa — pose des questions à tes documents

🇬🇧 [English version](README.md)

[![tests](https://github.com/Mariyalahrech/docqa/actions/workflows/tests.yml/badge.svg)](https://github.com/Mariyalahrech/docqa/actions/workflows/tests.yml)

`docqa` est un assistant RAG (*Retrieval-Augmented Generation*). Tu lui donnes des PDF, des notes
Markdown ou des fichiers texte, puis tu poses des questions en langage naturel. Il répond
**uniquement à partir de tes documents** et **cite la source** (fichier et page) de chaque affirmation.
Il fonctionne **gratuitement et hors ligne** avec un modèle local (Ollama), ou avec l'API Claude.

![Interface web de docqa](docs/demo.png)

## Fonctionnalités

- **Interface web de conversation** (Streamlit) : glisse tes fichiers et discute ; la réponse s'écrit en direct, avec une carte par source citée (fichier, page, phrase clé).
- **Ligne de commande** : `index`, `search`, `ask`, `chat`, `eval`.
- Lecture des **PDF** (avec numéros de page), **Markdown** (découpé selon les titres : la citation nomme la section) et **texte**.
- **Recherche hybride** : TF-IDF (les mots) + embeddings (le sens), combinés par fusion des rangs (RRF).
- **Questions de suivi** : dans une conversation, une question comme « et son pire cas ? » est réécrite en question complète avant la recherche.
- **Alerte d'invention** : signale une réponse dont les mots sont surtout absents des passages cités.
- **Deux moteurs de réponse** : Ollama (local, gratuit, privé) par défaut, ou Claude (API, citations natives).
- **Évaluation chiffrée** de la recherche sur un jeu de 35 questions.
- **35 tests unitaires** lancés automatiquement par GitHub Actions (Linux et Windows, Python 3.10 et 3.13).

## Résultats de l'évaluation

Pour chaque question du [jeu d'évaluation](eval/questions.jsonl), on vérifie si la recherche retrouve
le passage qui contient la réponse (34 passages, 8 fichiers de notes de cours d'exemple, k = 5) :

| Recherche | Bon passage en 1re position | Bon passage dans le top 5 | MRR |
|---|---|---|---|
| TF-IDF (mots) | 83 % | 94 % | 0,87 |
| Embeddings seuls (sens) | 91 % | 100 % | 0,94 |
| Hybride (RRF, par défaut) | 86 % | 100 % | 0,93 |

Modèle d'embeddings : `embeddinggemma` via Ollama. Le MRR (*mean reciprocal rank*) vaut 1 si le bon
passage est toujours premier, 0,5 s'il est toujours deuxième. Le jeu de questions est petit et écrit
à la main : ces chiffres servent à comparer les méthodes entre elles, pas à prédire la qualité sur
d'autres documents. Les deux méthodes « par le sens » trouvent toujours le bon passage dans le top 5 ;
les embeddings seuls le classent premier un peu plus souvent ici (2 questions sur 35). L'hybride reste
le choix par défaut, car la recherche par mots est plus fiable sur les termes exacts (`LEFT JOIN`, `O(n)`).
Pour refaire la mesure : `docqa index examples/docs` puis `docqa eval`.

### Questions de suivi

Dans une conversation, « et son pire cas ? » ne dit pas *de quoi* on parle. Un
[deuxième jeu](eval/suivis.jsonl) de 30 questions (20 suivis, 10 changements de sujet) compare trois
stratégies, recherche hybride, k = 5 :

| Stratégie | Suivis : 1re position / top 5 | Changements de sujet : 1re / top 5 |
|---|---|---|
| Question seule | 85 % / 90 % | 100 % / 100 % |
| Questions précédentes + question, collées | 100 % / 100 % | 80 % / 100 % |
| Question réécrite par le modèle (par défaut) | 90 % / 90 % | 100 % / 100 % |

Coller l'historique est le meilleur sur les suivis, mais entraîne l'ancien sujet dans les nouveaux.
La réécriture (llama3.2, température 0) aide les suivis sans nuire aux changements de sujet ; avec
les embeddings seuls, le gain est plus net (suivis en 1re position : 60 % → 90 %). Pour refaire la
mesure : `docqa eval eval/suivis.jsonl`.

## Architecture

```text
 fichiers ─► loader ─► chunker ─► retriever ─────────────────► answer ─────────► réponse + sources
           PDF/MD/TXT  passages   TF-IDF  ┐                    Ollama (local)
           → pages     ~800 car.          ├─ fusion RRF ─► top k   ou Claude (API)
                       chevauchants  embeddings ┘
```

| Fichier | Rôle |
|---|---|
| `docqa/loader.py` | Lit les fichiers et les transforme en pages de texte |
| `docqa/chunker.py` | Coupe les pages en sections (titres Markdown) puis en passages qui se chevauchent |
| `docqa/retriever.py` | Recherche TF-IDF, par embeddings ou hybride, et sauvegarde de l'index |
| `docqa/answer.py` | Envoie les passages au modèle (Ollama ou Claude), vérifie les citations et l'appui |
| `docqa/evaluate.py` | Mesure la qualité de la recherche (hit@1, hit@k, MRR) |
| `docqa/cli.py` | Ligne de commande |
| `docqa/app.py` | Interface web Streamlit |

Les choix de conception sont expliqués pas à pas dans [EXPLICATIONS.md](EXPLICATIONS.md).

## Installation

Il faut Python 3.10 ou plus récent. Choisis les commandes de ton système.

**Windows (PowerShell)**

```powershell
git clone https://github.com/Mariyalahrech/docqa.git
cd docqa
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Si PowerShell refuse d'activer l'environnement, lance d'abord
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

**macOS / Linux**

```bash
git clone https://github.com/Mariyalahrech/docqa.git
cd docqa
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Modèles locaux (gratuit, par défaut)

1. Installe Ollama depuis [ollama.com/download](https://ollama.com/download) et lance-le.
2. Télécharge les deux modèles (une seule fois, environ 2,6 Go en tout) :

```bash
ollama pull llama3.2          # rédige les réponses
ollama pull embeddinggemma    # calcule les embeddings pour la recherche par le sens
```

Il faut environ 8 Go de RAM. Sans Ollama, `docqa index <dossier> --no-embed` crée un index
TF-IDF seul, et `docqa search` fonctionne quand même.

### Option : Claude (API payante)

Crée une clé sur [platform.claude.com](https://platform.claude.com), puis :

```powershell
$env:ANTHROPIC_API_KEY="ta-clé"          # Windows PowerShell
export ANTHROPIC_API_KEY="ta-clé"        # macOS / Linux
```

et ajoute `--llm claude` aux commandes. Ne mets jamais ta clé dans un fichier du dépôt.

## Utilisation

**Interface web :**

```bash
docqa-web
```

La page s'ouvre dans le navigateur. Sans fichier ajouté, elle utilise les notes d'exemple.

**Ligne de commande :**

```bash
docqa index examples/docs                 # 1. indexer un dossier
docqa search "complexité d'un tas"        # 2. voir les passages trouvés
docqa ask "Comment éviter le pire cas du tri rapide ?"   # 3. poser une question
docqa chat                                # 4. mode conversation
docqa eval                                # 5. mesurer la qualité de la recherche
docqa --llm claude ask "..."              # avec Claude au lieu d'Ollama
```

Options utiles : `--mode tfidf|embeddings|hybrid` pour choisir la recherche, `-k 8` pour envoyer
plus de passages au modèle, `--model qwen2.5:7b` pour un autre modèle Ollama (meilleur en français,
mais plus lourd), `--index chemin.json` pour garder plusieurs index.

## Tests

```bash
pytest
```

Les tests remplacent Ollama et l'API par de faux clients : ils marchent hors ligne et ne coûtent rien.
GitHub Actions les lance à chaque `git push`.

## Limites et pistes d'amélioration

- Un petit modèle local (llama3.2, 3 milliards de paramètres) répond moins bien que Claude et oublie
  parfois de citer ; le programme retire les citations inventées, mais ne peut pas en ajouter.
- Les PDF scannés (images) n'ont pas de texte : il faudrait de l'OCR.
- Le score d'appui compare des mots, pas des sens : une bonne reformulation peut avoir un score bas.
  C'est un avertissement, pas une preuve.
- Le modèle de 3 milliards de paramètres rate parfois la réécriture d'une question de suivi ; un plus
  gros modèle ferait mieux.
- Pistes : évaluer aussi la qualité des réponses (pas seulement de la recherche), reclasser les
  passages avec un cross-encoder.

## Licence

MIT
