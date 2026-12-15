# Graphes — notes de cours (exemple)

## Représentation

Un graphe se représente par une matrice d'adjacence (tableau n × n, accès O(1) à une arête mais
O(n²) mémoire) ou par des listes d'adjacence (une liste de voisins par sommet, O(n + m) mémoire).
Les listes d'adjacence conviennent mieux aux graphes creux, qui ont peu d'arêtes.

## Parcours en largeur

Le parcours en largeur (BFS) explore les sommets niveau par niveau à l'aide d'une file.
Dans un graphe non pondéré, il trouve le plus court chemin en nombre d'arêtes depuis la source.
Sa complexité est O(n + m).

## Parcours en profondeur

Le parcours en profondeur (DFS) suit un chemin le plus loin possible avant de revenir en arrière,
avec une pile ou la récursion. Il sert à détecter des cycles, à trouver les composantes connexes et
à calculer un tri topologique d'un graphe orienté acyclique : on ajoute chaque sommet à la liste
au moment où son exploration se termine, puis on inverse la liste.

## Algorithme de Dijkstra

L'algorithme de Dijkstra calcule les plus courts chemins depuis une source dans un graphe dont les
poids sont positifs ou nuls. Il retire à chaque étape le sommet de distance minimale d'une file de
priorité, puis relâche ses arêtes sortantes. Avec un tas binaire, il coûte O((n + m) log n).
Il ne fonctionne pas avec des poids négatifs : il faut alors utiliser Bellman-Ford, en O(n·m),
qui détecte aussi les cycles de poids négatif.

## Arbre couvrant de poids minimum

Un arbre couvrant de poids minimum relie tous les sommets avec un coût total minimal.
L'algorithme de Kruskal trie les arêtes par poids croissant et ajoute chaque arête qui ne crée pas
de cycle, en utilisant une structure union-find. L'algorithme de Prim fait grandir un seul arbre à
partir d'un sommet, en ajoutant toujours l'arête la moins chère qui sort de l'arbre.
