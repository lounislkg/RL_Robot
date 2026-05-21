# Project : Reinforcement Learning, Tabular representation and Linear function approximation using Direct Utility Estimation (DUE).

## General Instructions

- This project is a Python project
- I want to keep control over the code and the implementation, so I will provide you with specific instructions and guidelines to follow.
- I want you to ask me questions if you need clarification on any part of the project or if you need more information to complete a task. Don't interpret or assume anything without asking me first.
- Don't write any code without my explicit instructions. I want to review and approve the code before it is implemented.

## Project Overview
L'objectif de ce travail est de résoudre le problème de l'apprentissage de l'utilité des états dans un environnement de type _Grid World_. Nous utilisons ici la méthode de l'**Estimation Directe d'Utilité (DUE)**.

### 1.1 Direct Utility Estimation (DUE)

Le DUE est une méthode d'apprentissage par renforcement qui traite l'utilité d'un état comme un problème d'apprentissage supervisé. Pour chaque état $s$, l'utilité $U(s)$ est définie comme l'espérance de la somme des récompenses futures (le _Return_) à partir de cet état :

$$U(s) = E \left[ \sum_{t=0}^{\infty} \gamma^t R_t \right]$$

Dans notre implémentation, l'agent génère des trajectoires complètes (épisodes) jusqu'à atteindre un état terminal. À la fin de chaque épisode, il calcule les récompenses totales observées pour mettre à jour la valeur moyenne de chaque état visité.

### 1.2 Causalité et Propagation (Reward-to-go)

Une distinction cruciale a été faite durant le développement : la récompense doit être associée à l'état d'origine (celui où l'action a été prise). Pour assurer une convergence stable, nous utilisons le calcul du **Reward-to-go** en parcourant le chemin de l'épisode **en sens inverse**. Cela permet à la récompense finale (le trésor) de se propager efficacement vers les états initiaux, créant ainsi un gradient d'utilité.

----------

## 2. Architecture du Système

Le projet est structuré selon une architecture orientée objet pour séparer la logique du monde de celle de l'intelligence artificielle.

### 2.1 Environnement (GridWorld)

L'environnement modélise les mondes demandés (4x3 et 10x10). Il gère :

-   **Les collisions :** Rebondir sur les murs et obstacles.
    
-   **Les états terminaux :** Fin de partie en cas de succès (Trésor) ou d'échec (Trou).
    
-   **Le coût du mouvement :** Un malus fixe (`step_cost`) est appliqué à chaque action pour encourager la recherche du chemin le plus court.
    

### 2.2 Agent Tabulaire

L'agent utilise un dictionnaire ou une matrice pour stocker l'utilité de chaque case. Sa politique de décision est **$\epsilon$-greedy** :

-   **Exploitation :** Choisir l'action menant au voisin ayant la plus haute utilité.
    
-   **Exploration :** Choisir une action aléatoire avec une probabilité $\epsilon$ pour découvrir de nouveaux chemins.
    

----------

## 3. Implémentation du Moteur d'Apprentissage

La fonction de mise à jour (`update`) est le cœur de l'agent. Elle intègre trois paramètres clés pour tester différentes dynamiques d'apprentissage :

1.  **Récompense du monde :** Les valeurs intrinsèques (+1 ou -1).
    
2.  **Step Malus :** Un coût fixe par pas (ex: -0.04) pour optimiser le trajet.
    
3.  **Gamma ($\gamma$) :** Un facteur de remise pour pondérer l'importance du futur.
## 4. Debugging et Observations Actuelles

Lors des premiers tests, deux points critiques ont été identifiés pour le bon fonctionnement de la version tabulaire :

- Sens de parcours : L'importance du reversed(path) pour éviter que seule la dernière case ne soit mise à jour.

- Attribution : S'assurer que la récompense obtenue après une action est bien liée à l'état précédent (l'état où l'agent se trouvait avant de bouger).

Il y a quelques bugs dans le système actuel, j'aimerais comprendre d'où ils viennent et comment les corriger. Voici les principaux problèmes que j'ai rencontrés :
-   Parfois j'ai une matrice remplie de 1.0, ce qui est incorrect. Cela peut être dû à une mauvaise initialisation des valeurs d'utilité ou à une mise à jour incorrecte lors de l'apprentissage. 
-   J'ai l'impression que la matrice ne change pas à chaque étape de la boucle for dans le main, ce qui suggère que les mises à jour ne sont pas appliquées correctement. Cela pourrait être lié à la manière dont les récompenses sont calculées ou à la logique de mise à jour des valeurs d'utilité.

