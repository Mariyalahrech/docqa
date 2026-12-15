# Génie logiciel — notes de cours (exemple)

## Tests

Un test unitaire vérifie une petite unité de code, comme une fonction, isolée du reste. Un test
d'intégration vérifie que plusieurs modules fonctionnent ensemble. Un objet simulé (mock) remplace
une dépendance externe, comme une base de données ou une API, pour tester sans elle. La couverture de
code mesure la proportion des lignes exécutées par les tests, mais une couverture de 100 % ne prouve
pas l'absence de bogues. En développement piloté par les tests (TDD), on écrit d'abord un test qui
échoue, puis le code minimal pour le faire passer, puis on réusine.

## Patrons de conception

Le patron Singleton garantit qu'une classe n'a qu'une seule instance. Le patron Observateur permet à
des objets abonnés d'être avertis automatiquement quand un sujet change d'état, comme dans les
interfaces graphiques. Le patron Stratégie encapsule une famille d'algorithmes interchangeables
derrière une même interface. Le patron Fabrique délègue la création d'objets à une méthode dédiée.

## Principes SOLID

Le principe de responsabilité unique dit qu'une classe ne devrait avoir qu'une seule raison de
changer. Le principe ouvert-fermé dit qu'on étend le comportement sans modifier le code existant.
Le principe de substitution de Liskov exige qu'une sous-classe puisse remplacer sa classe mère sans
casser le programme. L'inversion des dépendances recommande de dépendre d'abstractions plutôt que
d'implémentations concrètes.

## Méthodes agiles

Scrum organise le travail en sprints de une à quatre semaines. Le product owner priorise le carnet de
produit (backlog), le scrum master facilite le processus et l'équipe livre un incrément à chaque
sprint. La mêlée quotidienne dure environ quinze minutes. La rétrospective, à la fin du sprint, sert
à améliorer la façon de travailler.

## Intégration continue

L'intégration continue consiste à fusionner souvent le code dans la branche principale ; à chaque
fusion, un serveur compile le projet et lance automatiquement les tests, pour détecter les erreurs
tôt. Le déploiement continu va plus loin en mettant automatiquement en production chaque version
qui passe les tests.
