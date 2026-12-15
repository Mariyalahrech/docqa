# Structures de données — notes de cours (exemple)

## Tables de hachage

Une table de hachage associe des clés à des valeurs grâce à une fonction de hachage.
L'insertion, la recherche et la suppression se font en temps moyen O(1).
Dans le pire cas, si toutes les clés entrent en collision, ces opérations deviennent O(n).
Les collisions se gèrent par chaînage (une liste par case) ou par adressage ouvert
(sondage linéaire, quadratique ou double hachage). Le facteur de charge est le nombre
d'éléments divisé par le nombre de cases ; on redimensionne la table quand il dépasse environ 0,75.

## Arbres binaires de recherche

Dans un arbre binaire de recherche, chaque nœud a une clé plus grande que celles de son
sous-arbre gauche et plus petite que celles de son sous-arbre droit. Les opérations coûtent
O(h), où h est la hauteur. Un arbre équilibré (AVL, rouge-noir) garantit h = O(log n).
Un parcours en ordre (infixe) visite les clés en ordre croissant.

## Tas binaires

Un tas binaire est un arbre complet où chaque parent est plus petit que ses enfants (tas-min).
Il se stocke dans un tableau : les enfants de l'indice i sont aux indices 2i + 1 et 2i + 2.
Insérer ou retirer le minimum coûte O(log n). Les tas servent à implémenter les files de
priorité, par exemple dans l'algorithme de Dijkstra.
