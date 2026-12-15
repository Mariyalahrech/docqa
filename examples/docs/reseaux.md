# Réseaux — notes de cours (exemple)

## Modèle en couches

Le modèle TCP/IP comporte quatre couches : accès réseau, Internet (IP), transport (TCP, UDP) et
application (HTTP, DNS). Chaque couche ajoute son en-tête aux données : c'est l'encapsulation.

## TCP et UDP

TCP est orienté connexion et fiable : il établit la connexion par une poignée de main en trois temps
(SYN, SYN-ACK, ACK), numérote les segments, retransmet ceux qui sont perdus et livre les données dans
l'ordre. Il contrôle aussi le flux et la congestion. UDP envoie des datagrammes sans connexion ni
garantie de livraison, avec moins de délai : on l'utilise pour la voix sur IP, les jeux en ligne
ou le DNS.

## Adresses IP

Une adresse IPv4 compte 32 bits, écrite en quatre octets décimaux. La notation CIDR /24 indique que
les 24 premiers bits identifient le réseau, ce qui laisse 256 adresses dont 254 utilisables pour
les hôtes. IPv6 utilise des adresses de 128 bits pour pallier la pénurie d'adresses IPv4. Le NAT
permet à plusieurs appareils d'un réseau privé de partager une seule adresse publique.

## DNS et HTTP

Le DNS traduit un nom de domaine, comme polymtl.ca, en adresse IP. HTTP est le protocole du Web :
le client envoie une requête avec une méthode (GET pour lire, POST pour envoyer des données) et le
serveur répond avec un code d'état, par exemple 200 pour un succès, 404 si la ressource est
introuvable et 500 pour une erreur du serveur. HTTPS chiffre les échanges avec TLS.
