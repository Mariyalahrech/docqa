# docqa — pose des questions à tes documents

`docqa` est un assistant RAG (*Retrieval-Augmented Generation*) en ligne de commande.
Tu lui donnes un dossier de PDF, de notes Markdown ou de fichiers texte, puis tu poses
des questions en langage naturel. Il répond **uniquement à partir de tes documents** et
**cite la source exacte** (fichier et page) de chaque affirmation. Exemple de sortie :

```text
$ docqa ask "Comment gérer les collisions dans une table de hachage ?"

Les collisions se gèrent par chaînage, avec une liste par case, ou par adressage
ouvert : sondage linéaire, quadratique ou double hachage[1].

Sources :
  [1] structures-de-donnees.md
```

Ça marche pour des notes de cours, de la documentation technique, des contrats,
des articles scientifiques : n'importe quel ensemble de documents.

## Fonctionnalités

- Lecture des **PDF** (avec numéros de page), **Markdown** et **texte**, dans un dossier et ses sous-dossiers.
- Découpage en passages qui se chevauchent, pour ne pas couper une idée en deux.
- Recherche **TF-IDF** locale (scikit-learn) : rapide, gratuite, sans GPU ni base vectorielle.
- Réponse générée au choix par un **modèle local gratuit** (Ollama, par défaut) ou par **Claude** (API Anthropic, citations natives) : chaque phrase est reliée au passage qui la justifie.
- Si la réponse n'est pas dans les documents, l'assistant le dit au lieu d'inventer.
- Commande `search` pour inspecter la recherche **sans appel à l'API**.
- 18 tests unitaires (pytest), sans réseau.

## Architecture

```
 dossier/ ──► loader ──► chunker ──► retriever (TF-IDF) ──► answer (Ollama/Claude) ──► réponse + sources
           PDF/MD/TXT   passages      top-k passages         passages numérotés
           → pages      de ~800 car.  les plus proches       + citations [n]
```

| Fichier | Rôle |
|---|---|
| `docqa/loader.py` | Lit les fichiers et les transforme en pages de texte |
| `docqa/chunker.py` | Coupe les pages en passages qui se chevauchent |
| `docqa/retriever.py` | Indexe les passages et trouve les plus pertinents (TF-IDF + similarité cosinus) |
| `docqa/answer.py` | Envoie les passages au modèle (Ollama ou Claude) et formate la réponse avec ses sources |
| `docqa/cli.py` | Commandes `index`, `search`, `ask`, `chat` |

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
$env:ANTHROPIC_API_KEY="sk-ant-..."   # seulement pour --llm claude : remplace par ta vraie clé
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
export ANTHROPIC_API_KEY="sk-ant-..."     # seulement pour --llm claude
```

### Choisir le moteur de réponse

**Option gratuite (par défaut) : Ollama, un modèle qui tourne sur ton ordinateur.**

1. Installe Ollama depuis [ollama.com/download](https://ollama.com/download) et lance-le.
2. Télécharge un modèle (environ 2 Go, une seule fois) : `ollama pull llama3.2`
3. C'est tout : `docqa ask "..."` l'utilise automatiquement.

Il faut environ 8 Go de RAM. Un autre modèle se choisit avec `--model`, par exemple
`docqa --model qwen2.5:7b ask "..."` (meilleur en français, mais plus lourd).

**Option API : Claude** (payant à l'usage, réponses de meilleure qualité). Crée une clé sur
[platform.claude.com](https://platform.claude.com), définis `ANTHROPIC_API_KEY` (lignes plus haut),
puis ajoute `--llm claude` : `docqa --llm claude ask "..."`. Ne mets jamais ta clé dans un fichier du dépôt.

`pytest` et `docqa search` marchent sans aucun des deux.

## Utilisation

```bash
# 1. Indexer un dossier (ici, les exemples fournis)
docqa index examples/docs

# 2. Voir les passages trouvés, sans appeler l'API
docqa search "complexité d'un tas binaire"

# 3. Poser une question (modèle local Ollama)
docqa ask "Quelle est la complexité d'insertion dans un tas ?"

# ... ou avec Claude
docqa --llm claude ask "Quelle est la complexité d'insertion dans un tas ?"

# 4. Mode conversation
docqa chat
```

Options utiles : `-k 8` pour donner plus de passages au modèle, `--chunk-size` et
`--overlap` à l'indexation, `--index chemin.json` pour garder plusieurs index.

## Tests

```bash
pytest
```

Les tests utilisent un faux client d'API : ils ne coûtent rien et marchent hors ligne.

## Limites et pistes d'amélioration

- TF-IDF compare des mots, pas des idées : « voiture » ne trouve pas « automobile ».
  Une recherche par *embeddings* (ou hybride) améliorerait les résultats.
- Les PDF scannés (images) n'ont pas de texte : il faudrait de l'OCR.
- Pistes : interface web (Streamlit), évaluation automatique de la qualité des réponses,
  historique de conversation.

## Licence

MIT
