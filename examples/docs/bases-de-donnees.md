# Bases de données — notes de cours (exemple)

## Modèle relationnel

Une base relationnelle stocke les données dans des tables. Chaque ligne est identifiée par une clé
primaire unique. Une clé étrangère est une colonne qui fait référence à la clé primaire d'une autre
table et garantit l'intégrité référentielle.

## Requêtes SQL

SELECT choisit les colonnes, FROM les tables, WHERE filtre les lignes. GROUP BY regroupe les lignes
pour calculer des agrégats comme COUNT, SUM ou AVG, et HAVING filtre les groupes après l'agrégation.
Une jointure interne (INNER JOIN) ne garde que les lignes qui ont une correspondance dans les deux
tables ; une jointure externe gauche (LEFT JOIN) garde toutes les lignes de la table de gauche, avec
NULL quand il n'y a pas de correspondance.

## Normalisation

La normalisation réduit la redondance pour éviter les anomalies de mise à jour. La première forme
normale exige des valeurs atomiques, sans liste dans une cellule. La deuxième forme normale exige en
plus que chaque attribut non clé dépende de toute la clé primaire, pas d'une partie seulement. La
troisième forme normale interdit les dépendances transitives : un attribut non clé ne doit pas
dépendre d'un autre attribut non clé.

## Index

Un index, souvent un arbre B+, accélère les recherches sur une colonne : on passe d'un parcours
complet de la table en O(n) à une recherche en O(log n). En contrepartie, chaque insertion ou mise à
jour doit aussi modifier l'index, et l'index occupe de l'espace disque.

## Transactions et propriétés ACID

Une transaction est un groupe d'opérations exécutées comme un tout. Les propriétés ACID sont
l'atomicité (tout ou rien), la cohérence (les contraintes restent respectées), l'isolation (les
transactions concurrentes ne se voient pas à moitié faites) et la durabilité (une fois validée, une
transaction survit à une panne, grâce au journal). COMMIT valide une transaction et ROLLBACK l'annule.
