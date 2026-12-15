# Algorithmes de tri — notes de cours (exemple)

## Tri par insertion

Le tri par insertion parcourt le tableau de gauche à droite et insère chaque élément à sa place
dans la partie déjà triée, en décalant les éléments plus grands. Il coûte O(n²) dans le pire cas,
mais seulement O(n) si le tableau est presque trié. Il est stable et trie en place. On l'utilise
souvent pour les petits tableaux, par exemple sous 16 éléments dans les implémentations hybrides.

## Tri fusion

Le tri fusion applique la stratégie diviser pour régner : on coupe le tableau en deux moitiés, on trie
chaque moitié récursivement, puis on fusionne les deux moitiés triées en un seul tableau. La fusion de
deux listes triées se fait en temps linéaire. La complexité est O(n log n) dans tous les cas. Le tri
fusion est stable, mais il demande O(n) mémoire supplémentaire pour le tableau temporaire.

## Tri rapide

Le tri rapide (quicksort) choisit un pivot, puis partitionne le tableau : les éléments plus petits que
le pivot à gauche, les plus grands à droite. On trie ensuite chaque partie récursivement. En moyenne il
coûte O(n log n) et il est très rapide en pratique grâce à une bonne localité en cache. Dans le pire
cas, par exemple un tableau déjà trié avec le premier élément comme pivot, il dégénère en O(n²). Choisir
le pivot au hasard ou prendre la médiane de trois éléments rend ce pire cas très improbable.
Le tri rapide n'est pas stable.

## Stabilité et borne inférieure

Un tri est stable s'il conserve l'ordre relatif des éléments égaux. C'est utile pour trier selon
plusieurs critères successifs : on trie d'abord par prénom, puis de façon stable par nom.
Aucun tri par comparaisons ne peut faire mieux que Ω(n log n) comparaisons dans le pire cas, car
l'arbre de décision doit avoir au moins n! feuilles.

## Tri par dénombrement

Le tri par dénombrement (counting sort) ne compare pas les éléments : il compte combien de fois
chaque valeur apparaît. Il fonctionne en O(n + k) quand les clés sont des entiers entre 0 et k.
Il dépasse donc la borne n log n, mais seulement pour de petites plages de valeurs entières.
