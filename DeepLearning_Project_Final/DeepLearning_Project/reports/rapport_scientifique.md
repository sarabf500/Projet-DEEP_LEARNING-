# Projet de Fin de Module Deep Learning

**Auteur : Sara Boufares

## Introduction

Ce rapport présente un projet complet de Deep Learning, réalisé dans le cadre d'un module d'ingénierie informatique. L'objectif est de construire et d'analyser des modèles de réseaux de neurones profonds pour la classification de données tabulaires, la vision par ordinateur et la modélisation de séquences, en utilisant la bibliothèque PyTorch. Le projet est structuré en trois parties principales, chacune explorant une architecture de réseau de neurones spécifique : les Multi-Layer Perceptrons (MLP) pour les données tabulaires, les Convolutional Neural Networks (CNN) pour les images, et les Recurrent Neural Networks (RNN), Long Short-Term Memory (LSTM), Gated Recurrent Units (GRU) et les modèles Seq2Seq pour les séquences.

Chaque partie comprend une exploration théorique approfondie, des implémentations pratiques avec PyTorch, des expérimentations, des visualisations, des comparaisons de performances et une analyse critique des résultats. L'ensemble du projet vise à démontrer une compréhension solide des concepts fondamentaux du Deep Learning et une maîtrise des outils nécessaires à leur application.

## Partie I : MLP pour Données Tabulaires

### Théorie

Le **Deep Learning** est une sous-catégorie de l'apprentissage automatique qui utilise des réseaux de neurones artificiels avec plusieurs couches (d'où le terme "profond") pour apprendre des représentations de données avec plusieurs niveaux d'abstraction. Ces réseaux sont capables d'apprendre des caractéristiques complexes directement à partir des données brutes, ce qui les rend particulièrement efficaces pour des tâches telles que la classification d'images, la reconnaissance vocale et le traitement du langage naturel.

Le **Perceptron** est l'unité de base d'un réseau de neurones. Il s'agit d'un algorithme d'apprentissage supervisé pour la classification binaire. Un perceptron prend plusieurs entrées numériques, les multiplie par des poids, additionne ces produits et applique une fonction d'activation pour produire une seule sortie. C'est le modèle le plus simple d'un neurone artificiel.

Un **Multi-Layer Perceptron (MLP)**, également connu sous le nom de réseau de neurones feedforward, est composé d'au moins trois couches de nœuds : une couche d'entrée, une ou plusieurs couches cachées et une couche de sortie. Chaque nœud d'une couche est connecté à tous les nœuds de la couche suivante. Les MLP sont des classifieurs universels, capables d'apprendre n'importe quelle fonction continue, ce qui les rend adaptés aux données tabulaires.

Dans PyTorch, `nn.Module` est la classe de base pour tous les modules de réseaux de neurones. Les modèles, les couches et les fonctions d'activation sont tous des instances de `nn.Module`. Il permet de gérer les paramètres du modèle, de les déplacer entre CPU et GPU, et de définir la méthode `forward()`.

`nn.Sequential` est un conteneur de modules qui les passe dans l'ordre dans lequel ils sont ajoutés. C'est un moyen simple de construire des réseaux de neurones où les couches sont empilées séquentiellement.

La méthode `forward()` définit le calcul effectué à chaque appel du module. C'est là que la logique de propagation avant du réseau est implémentée.

La méthode `backward()` est implicitement appelée lors de la rétropropagation. PyTorch utilise l'autograd pour calculer automatiquement les gradients des tenseurs. La **descente de gradient** est un algorithme d'optimisation itératif utilisé pour trouver le minimum local d'une fonction. Dans le contexte des réseaux de neurones, il ajuste les **paramètres** (poids et biais) du modèle pour minimiser la fonction de perte.

Le `state_dict` est un dictionnaire Python qui mappe chaque couche à ses tenseurs de paramètres. Il contient l'état complet du modèle, y compris les poids et les biais, et est essentiel pour la **sauvegarde de modèles** (`torch.save()`) et leur rechargement (`torch.load()`).

La distinction entre **GPU vs CPU** est cruciale pour la performance. Les GPU (Graphics Processing Units) sont conçus pour effectuer des calculs parallèles massifs, ce qui les rend beaucoup plus rapides que les CPU (Central Processing Units) pour l'entraînement des modèles de Deep Learning, qui impliquent de nombreuses opérations matricielles. PyTorch permet de déplacer facilement les tenseurs et les modèles entre ces deux types de dispositifs.

### Préparation des Données

Le **Breast Cancer Wisconsin Dataset** a été utilisé pour cette partie. Il contient des caractéristiques calculées à partir d'une image numérisée d'une masse mammaire, décrivant les caractéristiques des noyaux cellulaires dans l'image. L'objectif est de classer les tumeurs comme bénignes ou malignes.

**Analyse Exploratoire des Données (EDA):**

*   **Distribution des classes :** Vérification de l'équilibre entre les classes bénignes et malignes. Une distribution déséquilibrée peut nécessiter des techniques de suréchantillonnage ou de sous-échantillonnage.
*   **Corrélations :** Analyse des corrélations entre les différentes caractéristiques et avec la variable cible. Cela aide à identifier les caractéristiques les plus pertinentes et à détecter la multicolinéarité.
*   **Statistiques descriptives :** Calcul de la moyenne, de l'écart-type, des quartiles, etc., pour chaque caractéristique afin de comprendre leur distribution et leur échelle.

**Pré-traitement :**

*   **Valeurs manquantes :** Vérification et gestion des valeurs manquantes (imputation ou suppression).
*   **Normalisation (StandardScaler) :** Les caractéristiques sont mises à l'échelle pour avoir une moyenne de 0 et un écart-type de 1. Cela est crucial pour les réseaux de neurones, car cela aide les algorithmes d'optimisation à converger plus rapidement et évite que les caractéristiques avec de grandes valeurs dominent la fonction de perte.
*   **Train / Validation / Test Split :** Le dataset est divisé en trois ensembles : entraînement (pour ajuster les poids du modèle), validation (pour ajuster les hyperparamètres et éviter le surapprentissage) et test (pour évaluer la performance finale du modèle sur des données non vues).
*   **Conversion en Tensor :** Les données NumPy sont converties en tenseurs PyTorch, le format requis pour l'entraînement des modèles.

### Implémentations MLP

Deux implémentations de MLP ont été réalisées pour la classification tabulaire:

1.  **`MLP_Sequential` :** Utilise `nn.Sequential` pour une construction simple et linéaire du modèle. L'architecture est la suivante :
    *   `nn.Linear(input_size, hidden_size1)`
    *   `nn.ReLU()` (fonction d'activation)
    *   `nn.Dropout(dropout_prob)` (régularisation pour éviter le surapprentissage)
    *   `nn.Linear(hidden_size1, hidden_size2)`
    *   `nn.ReLU()`
    *   `nn.Dropout(dropout_prob)`
    *   `nn.Linear(hidden_size2, output_size)`
    *   `nn.Sigmoid()` (pour la classification binaire)

2.  **`CustomMLP(nn.Module)` :** Implémente le MLP en héritant de `nn.Module` et en définissant explicitement les couches et la logique `forward()`. L'architecture est identique à `MLP_Sequential`, mais offre plus de flexibilité pour des architectures complexes ou des flux de données non linéaires.

### Analyse des Paramètres

L'inspection des paramètres d'un modèle est essentielle pour comprendre sa structure et son état. `named_parameters()` permet d'accéder à tous les paramètres apprenables du modèle (poids et biais) avec leurs noms. Le `state_dict()` fournit un dictionnaire contenant l'état complet du modèle, y compris les paramètres et les buffers non apprenables. L'interprétation de ces paramètres permet de vérifier la taille des couches, les valeurs initiales et les modifications après l'entraînement.

### Initialisation des Poids

L'initialisation des poids a un impact significatif sur la convergence et la performance d'un réseau de neurones. Trois stratégies d'initialisation ont été comparées :

*   **Initialisation Gaussienne (`normal_`) :** Les poids sont échantillonnés à partir d'une distribution normale avec une moyenne de 0 et un petit écart-type. Peut entraîner des problèmes de vanishing/exploding gradients si l'échelle n'est pas appropriée.
*   **Initialisation Constante (`constant_`) :** Tous les poids sont initialisés à une valeur constante (par exemple, 0.1). Peut entraîner des problèmes de symétrie où tous les neurones d'une couche apprennent les mêmes caractéristiques.
*   **Initialisation Xavier (`xavier_uniform_`) :** Conçue pour maintenir l'échelle des activations et des gradients à travers les couches. Elle tire les poids d'une distribution uniforme ou normale avec une variance calculée en fonction du nombre d'entrées et de sorties de la couche. C'est une méthode couramment utilisée et efficace.

Les expérimentations ont montré que l'initialisation Xavier conduit généralement à une convergence plus rapide et à de meilleures performances finales, comme en témoignent les courbes de perte et les métriques d'évaluation.

### Sauvegarde et Rechargement de Modèles

La capacité de sauvegarder et de recharger des modèles est fondamentale pour le Deep Learning. `torch.save(model.state_dict(), path)` permet de sauvegarder les paramètres apprenables du modèle. `model.load_state_dict(torch.load(path))` permet de recharger ces paramètres dans une instance du modèle. Cela est crucial pour reprendre l'entraînement, déployer des modèles entraînés ou partager des modèles.

### Utilisation du GPU

Le script inclut une détection automatique du dispositif disponible (`cuda` pour NVIDIA GPU, `mps` pour Apple Silicon GPU, ou `cpu`). L'utilisation du GPU accélère considérablement l'entraînement des modèles, en particulier pour les grands datasets et les architectures complexes.

### Évaluation

Les performances du modèle sont évaluées à l'aide de plusieurs métriques :

*   **Accuracy :** Proportion de prédictions correctes.
*   **Precision :** Proportion de vrais positifs parmi toutes les prédictions positives.
*   **Recall :** Proportion de vrais positifs parmi tous les positifs réels.
*   **F1-score :** Moyenne harmonique de la précision et du rappel, utile pour les classes déséquilibrées.
*   **Confusion Matrix :** Tableau résumant les performances d'un algorithme de classification, montrant les vrais positifs, vrais négatifs, faux positifs et faux négatifs.
*   **ROC Curve (Receiver Operating Characteristic) :** Graphique montrant le compromis entre le taux de vrais positifs et le taux de faux positifs à différents seuils de classification.
*   **AUC (Area Under the Curve) :** Mesure de la capacité du classifieur à distinguer les classes. Une AUC plus élevée indique une meilleure performance.

### Analyse Critique

*   **`MLP_Sequential` vs `CustomMLP` :** Bien que fonctionnellement similaires pour des architectures simples, `CustomMLP` offre une plus grande flexibilité et un meilleur contrôle pour des modèles plus complexes ou des logiques de `forward()` non standard. `nn.Sequential` est idéal pour des empilements de couches simples et rapides.
*   **Initialisations :** L'initialisation Xavier s'est avérée la plus robuste, permettant une convergence stable et rapide. Les initialisations gaussiennes et constantes peuvent entraîner des problèmes de convergence ou de performance si elles ne sont pas finement ajustées.
*   **Effet du nombre de couches :** L'augmentation du nombre de couches cachées peut permettre au modèle d'apprendre des représentations plus complexes, mais augmente également le risque de surapprentissage et la complexité computationnelle. Un équilibre doit être trouvé en utilisant des techniques de régularisation comme le Dropout.

### Réponse à la Question de Synthèse

Le Deep Learning, avec ses architectures multi-couches, a révolutionné la manière dont les machines traitent et interprètent les données. Au cœur de cette révolution se trouve le Multi-Layer Perceptron (MLP), un modèle fondamental qui, malgré sa simplicité apparente, est capable de résoudre une multitude de problèmes complexes, notamment la classification de données tabulaires. Pour comprendre l'efficacité des MLP, il est impératif de se pencher sur les mécanismes sous-jacents qui régissent leur apprentissage et leur fonctionnement.

Un MLP est essentiellement une cascade de perceptrons, organisés en couches. Chaque perceptron, ou neurone artificiel, reçoit des entrées, les pondère, les somme, puis applique une fonction d'activation non linéaire pour produire une sortie. Cette non-linéarité est cruciale, car elle permet au réseau de modéliser des relations complexes et non linéaires dans les données, ce qui serait impossible avec de simples modèles linéaires. Sans ces fonctions d'activation (comme ReLU, Sigmoid, Tanh), un MLP, quelle que soit sa profondeur, se réduirait à un simple modèle linéaire, incapable de capturer les nuances des données du monde réel.

La puissance d'un MLP réside dans sa capacité à apprendre des représentations hiérarchiques des données. Les couches d'entrée reçoivent les caractéristiques brutes. Les premières couches cachées apprennent des caractéristiques de bas niveau, qui sont ensuite combinées par les couches suivantes pour former des représentations de plus haut niveau et plus abstraites. Par exemple, dans un problème de classification de données tabulaires comme le Breast Cancer Wisconsin Dataset, les premières couches pourraient apprendre à identifier des motifs dans les mesures de taille ou de texture des cellules, tandis que les couches plus profondes combineraient ces motifs pour distinguer les tumeurs bénignes des malignes. Cette capacité à construire des représentations de plus en plus abstraites est ce qui confère aux MLP leur flexibilité et leur puissance.

L'apprentissage dans un MLP est un processus itératif guidé par la **descente de gradient**. Après avoir effectué une propagation avant (`forward()`) pour générer une prédiction, la différence entre cette prédiction et la vérité terrain est quantifiée par une fonction de perte. La rétropropagation (`backward()`) utilise ensuite le calcul différentiel pour déterminer comment chaque poids et biais du réseau a contribué à l'erreur. Ces contributions, appelées gradients, sont ensuite utilisées par l'optimiseur (comme Adam) pour ajuster les **paramètres** du modèle dans la direction qui minimise la perte. Ce cycle de propagation avant, calcul de la perte, rétropropagation et mise à jour des poids est répété sur de nombreuses époques jusqu'à ce que le modèle converge vers une solution optimale.

La gestion des paramètres est facilitée par des outils comme `named_parameters()` et `state_dict()` de PyTorch. `named_parameters()` offre une vue détaillée de chaque paramètre apprenable, permettant aux développeurs de comprendre la structure interne du modèle et de suivre l'évolution des poids. Le `state_dict()` est un mécanisme robuste pour la **sauvegarde et le rechargement de modèles**, garantissant que l'état entraîné d'un modèle peut être préservé et réutilisé. Cela est crucial pour la reproductibilité, le déploiement de modèles en production et la poursuite de l'entraînement.

L'efficacité de l'entraînement est également fortement influencée par le choix du matériel. La distinction entre **GPU et CPU** est fondamentale. Les CPU sont des processeurs polyvalents, excellents pour les tâches séquentielles. Les GPU, en revanche, sont optimisés pour le traitement parallèle de grandes quantités de données, ce qui est précisément ce que requièrent les opérations matricielles intensives du Deep Learning. L'utilisation d'un GPU peut réduire le temps d'entraînement de jours à des heures, voire des minutes, rendant la recherche et l'expérimentation beaucoup plus rapides. PyTorch offre une abstraction transparente pour basculer entre CPU et GPU, permettant aux développeurs de tirer parti de l'accélération matérielle sans réécrire leur code.

Enfin, la robustesse et la généralisation d'un MLP dépendent de plusieurs facteurs, y compris l'initialisation des poids et les techniques de régularisation. Une bonne **initialisation des poids**, comme l'initialisation Xavier, aide à prévenir les problèmes de vanishing ou exploding gradients au début de l'entraînement, assurant une convergence plus stable. Des techniques comme le Dropout, qui désactive aléatoirement des neurones pendant l'entraînement, empêchent le réseau de trop s'appuyer sur des caractéristiques spécifiques et améliorent sa capacité à généraliser à des données non vues. En somme, les MLP, bien que conceptuellement simples, sont des outils puissants et polyvalents en Deep Learning, dont l'efficacité est maximisée par une compréhension approfondie de leurs principes fondamentaux et une application judicieuse des meilleures pratiques.

## Partie II : CNN et Vision par Ordinateur

### Théorie

Les **Convolutional Neural Networks (CNN)** sont une classe de réseaux de neurones profonds spécialement conçus pour traiter des données ayant une topologie de grille, comme les images. Contrairement aux MLP qui traitent les images comme des vecteurs plats, les CNN exploitent la structure spatiale des pixels.

**Pourquoi MLP échoue sur les images :** Les MLP traitent chaque pixel d'une image comme une caractéristique indépendante. Pour une image de 28x28 pixels, cela représente 784 entrées. Pour des images plus grandes, le nombre de paramètres devient astronomique, rendant l'entraînement impraticable et le modèle sujet au surapprentissage. De plus, les MLP ne tiennent pas compte de la **localité spatiale** (la relation entre les pixels voisins) ni de l'invariance aux translations (un objet reste le même même s'il est déplacé dans l'image).

Les CNN résolvent ces problèmes grâce à plusieurs concepts clés :

*   **Localité spatiale :** Les couches convolutives appliquent des filtres (noyaux) sur de petites régions locales de l'image, capturant ainsi les motifs locaux.
*   **Partage des poids :** Le même filtre est appliqué sur toute l'image. Cela réduit considérablement le nombre de paramètres et permet au réseau de détecter le même motif à différentes positions de l'image (invariance aux translations).
*   **Réceptive field :** La région de l'image d'entrée qui affecte la sortie d'un neurone particulier dans une couche convolutive. Il augmente avec la profondeur du réseau.
*   **Padding :** Ajout de zéros autour des bords de l'image d'entrée. Utilisé pour contrôler la taille de la carte de caractéristiques de sortie et pour s'assurer que les informations des bords ne sont pas perdues.
*   **Stride :** Le nombre de pixels par lequel le filtre se déplace sur l'image d'entrée. Un stride plus grand réduit la taille de la carte de caractéristiques de sortie.
*   **Pooling :** Opération de sous-échantillonnage qui réduit la dimensionnalité spatiale des cartes de caractéristiques, réduisant ainsi le nombre de paramètres et la complexité computationnelle, tout en rendant le modèle plus robuste aux petites variations de position. Les types courants sont **Max Pooling** (prend la valeur maximale dans la fenêtre) et **Average Pooling** (prend la moyenne).
*   **Convolution 1x1 :** Un filtre de taille 1x1. Il ne capture pas de contexte spatial, mais est utilisé pour la réduction de la dimensionnalité (nombre de canaux) ou pour ajouter de la non-linéarité entre les canaux, sans affecter les dimensions spatiales.
*   **LeNet :** L'un des premiers CNN, développé par Yann LeCun. Il a démontré l'efficacité des CNN pour la reconnaissance de chiffres manuscrits et a posé les bases des architectures CNN modernes.

### Implémentations Manuelles

Pour une meilleure compréhension des opérations fondamentales des CNN, des implémentations manuelles de la corrélation croisée 2D et des opérations de pooling ont été réalisées :

*   **`cross_correlation_2d(X, K)` :** Calcule la corrélation croisée entre une matrice d'entrée `X` et un noyau `K`. C'est l'opération de base de la convolution (sans retournement du noyau).
*   **`max_pooling(X, pool_size)` :** Applique l'opération de max pooling sur une matrice `X` avec une taille de fenêtre `pool_size`.
*   **`average_pooling(X, pool_size)` :** Applique l'opération d'average pooling sur une matrice `X` avec une taille de fenêtre `pool_size`.

Ces implémentations manuelles ont été comparées aux couches `nn.Conv2d`, `nn.MaxPool2d` et `nn.AvgPool2d` de PyTorch pour valider leur fonctionnement et comprendre les détails de leur implémentation.

### Calculs Manuels de Taille de Sortie

Il est crucial de comprendre comment les dimensions des cartes de caractéristiques évoluent à travers les couches convolutives et de pooling. Les formules générales sont :

*   **Taille de sortie de convolution :** `(W - F + 2P) / S + 1`, où `W` est la taille d'entrée, `F` la taille du filtre, `P` le padding, et `S` le stride.
*   **Taille de sortie de pooling :** `(W - F) / S + 1`, où `W` est la taille d'entrée, `F` la taille de la fenêtre de pooling, et `S` le stride.

Des exemples numériques ont été fournis pour illustrer ces calculs étape par étape.

### CNN Principal : `ImprovedLeNet`

Une version améliorée de l'architecture LeNet a été implémentée pour la classification d'images sur le dataset Fashion-MNIST. L'architecture est la suivante :

*   `Conv2d` (1 canal d'entrée, 32 filtres, noyau 3x3, padding 1) → `ReLU` → `MaxPool2d` (noyau 2x2, stride 2)
*   `Conv2d` (32 canaux d'entrée, 64 filtres, noyau 3x3) → `ReLU` → `MaxPool2d` (noyau 2x2, stride 2)
*   `nn.Flatten()`
*   `nn.Linear` (couche entièrement connectée) → `ReLU`
*   `nn.Linear` (couche de sortie) → `Softmax` (implicite avec `CrossEntropyLoss`)

### Études Comparatives

Plusieurs études comparatives ont été menées pour évaluer l'impact des hyperparamètres sur la performance du CNN :

*   **Padding :** Tester différentes valeurs de padding (0, 1, 2) pour observer leur effet sur la taille des cartes de caractéristiques et la préservation des informations des bords.
*   **Stride :** Comparer les strides (1, 2) pour analyser leur impact sur la réduction de la dimensionnalité et la vitesse de calcul.
*   **Pooling :** Comparer Max Pooling et Average Pooling. Max Pooling est généralement plus efficace pour capturer les caractéristiques les plus saillantes, tandis qu'Average Pooling conserve plus d'informations de fond.
*   **Nombre de filtres :** Tester différents nombres de filtres (16, 32, 64) pour comprendre leur influence sur la capacité du modèle à apprendre des représentations complexes.
*   **Convolution 1x1 :** Évaluer l'impact de l'ajout ou non de couches de convolution 1x1 pour la réduction de la dimensionnalité ou l'ajout de non-linéarité.

### Visualisation

La visualisation est essentielle pour comprendre ce que les CNN apprennent :

*   **Feature Maps :** Visualisation des sorties des couches convolutives pour observer les caractéristiques que le réseau détecte à différentes étapes.
*   **Activations :** Visualisation des activations après les fonctions non linéaires pour comprendre comment les informations sont transformées.
*   **Filtres appris :** Visualisation des poids des filtres convolutifs pour voir les motifs de bas niveau (bords, textures) que le réseau a appris à reconnaître.

Ces visualisations sont interprétées scientifiquement pour expliquer le comportement du modèle.

### Comparaison MLP vs CNN

Un `ImageMLP` a été construit pour la classification d'images afin de le comparer au CNN. Les métriques suivantes ont été comparées :

*   **Accuracy :** Le CNN surpasse généralement le MLP sur les tâches de vision en raison de sa capacité à exploiter la structure spatiale.
*   **Temps d'entraînement :** Les CNN peuvent être plus lents à entraîner en raison de la complexité des opérations convolutives, mais sont plus efficaces en termes de paramètres pour une performance donnée.
*   **Paramètres :** Les CNN ont un nombre de paramètres beaucoup plus faible que les MLP pour des performances comparables sur les images, grâce au partage des poids.
*   **Généralisation :** Les CNN généralisent mieux aux nouvelles images grâce à l'invariance aux translations et à la capacité à apprendre des caractéristiques robustes.

### Évaluation

Les performances du CNN sont évaluées à l'aide des métriques suivantes :

*   **Accuracy**
*   **Precision**
*   **Recall**
*   **F1-score**
*   **Confusion Matrix**

### Réponse à la Question de Synthèse

La transition des Multi-Layer Perceptrons (MLP) aux Convolutional Neural Networks (CNN) marque une étape fondamentale dans l'évolution du Deep Learning, particulièrement pour les tâches de vision par ordinateur. La question de savoir pourquoi les MLP échouent là où les CNN excellent sur les données d'image est au cœur de cette évolution et révèle les limitations inhérentes aux architectures neuronales traditionnelles face à la complexité visuelle.

Les MLP, par leur nature, traitent chaque entrée comme un élément indépendant. Lorsqu'une image est présentée à un MLP, elle est d'abord aplatie en un vecteur unidimensionnel, où chaque pixel devient une caractéristique distincte. Pour une image de taille modeste, par exemple 28x28 pixels (comme dans Fashion-MNIST), cela signifie 784 entrées. Pour des images plus grandes et en couleur, le nombre d'entrées explose, entraînant un nombre astronomique de poids à apprendre dans les premières couches. Cette approche ignore complètement la **localité spatiale** des pixels, c'est-à-dire le fait que les pixels voisins sont fortement corrélés et que les motifs significatifs (comme les bords, les textures) sont formés par des arrangements locaux de pixels. Un MLP ne peut pas intrinsèquement comprendre qu'un motif appris dans un coin de l'image est le même motif s'il apparaît dans un autre coin ; il devrait apprendre ce motif à chaque position possible, ce qui est inefficace et conduit à un surapprentissage massif et à une mauvaise généralisation.

Les CNN, en revanche, sont spécifiquement conçus pour exploiter la structure spatiale des images. Le concept clé est la **couche convolutive**, qui applique un petit filtre (ou noyau) sur l'image. Ce filtre balaye l'image, effectuant une opération de corrélation croisée avec de petites régions de l'image. Le résultat de cette opération est une "carte de caractéristiques" qui met en évidence la présence de motifs spécifiques (par exemple, des bords horizontaux, des coins) à différentes positions de l'image. L'innovation majeure ici est le **partage des poids** : le même filtre est utilisé sur toute l'image. Cela réduit drastiquement le nombre de paramètres du modèle par rapport à un MLP, car au lieu d'avoir des poids uniques pour chaque connexion pixel-neurone, un seul ensemble de poids de filtre est appris et réutilisé. Ce partage des poids confère aux CNN une **invariance aux translations**, ce qui signifie qu'un motif appris est reconnu quelle que soit sa position dans l'image, une propriété essentielle pour la vision par ordinateur.

Les opérations de **padding** et de **stride** contrôlent la manière dont le filtre interagit avec l'image. Le padding (ajout de zéros autour des bords) permet de préserver les informations des bords et de contrôler la taille de la carte de caractéristiques. Le stride (le pas de déplacement du filtre) permet de réduire la dimensionnalité spatiale de la carte de caractéristiques, réduisant ainsi la charge computationnelle et la sensibilité aux petites variations de position. Ces mécanismes sont fondamentaux pour la robustesse des CNN.

Après les couches convolutives, les **couches de pooling** (comme Max Pooling ou Average Pooling) réduisent davantage la dimensionnalité spatiale des cartes de caractéristiques. Max Pooling, en particulier, est efficace pour capturer les caractéristiques les plus saillantes et rendre le modèle plus tolérant aux déformations mineures. Cette réduction progressive de la dimensionnalité, combinée à l'extraction de caractéristiques de plus en plus abstraites par les couches convolutives successives, permet aux CNN de construire une **représentation hiérarchique** de l'image, allant des bords et textures de bas niveau aux formes et objets de haut niveau.

En résumé, les CNN surpassent les MLP sur les tâches de vision par ordinateur parce qu'ils sont architecturés pour respecter et exploiter la structure intrinsèque des données d'image. Leurs couches convolutives avec partage de poids, combinées aux opérations de pooling, leur permettent de détecter des motifs locaux, de réduire le nombre de paramètres, d'atteindre l'invariance aux translations et de construire des représentations hiérarchiques efficaces. Ces propriétés fondamentales font des CNN l'architecture de choix pour la vision par ordinateur, là où les MLP, par leur approche "aveugle" à la structure spatiale, sont intrinsèquement limités.

## Partie III : RNN, LSTM, GRU et Seq2Seq

### Théorie

Les **Recurrent Neural Networks (RNN)** sont des réseaux de neurones conçus pour traiter des données séquentielles, où l'ordre des éléments est important. Contrairement aux MLP et CNN qui traitent les entrées de manière indépendante, les RNN ont des connexions qui forment des boucles, leur permettant de maintenir un état interne (mémoire) qui capture les informations des étapes précédentes de la séquence.

*   **Modèles de langage :** Les RNN sont largement utilisés pour la modélisation de langage, où l'objectif est de prédire le mot suivant dans une séquence, étant donné les mots précédents. Cela est basé sur la **règle de chaîne** des probabilités, qui décompose la probabilité conjointe d'une séquence en un produit de **probabilités conditionnelles**.
*   **Perplexité :** Une métrique courante pour évaluer les modèles de langage. Une perplexité plus faible indique un meilleur modèle, car il est plus confiant dans ses prédictions.
*   **Backpropagation Through Time (BPTT) :** L'algorithme utilisé pour entraîner les RNN. Il déroule le réseau sur la séquence temporelle et applique la rétropropagation.
*   **Vanishing Gradient :** Un problème courant dans les RNN profonds ou longs, où les gradients deviennent extrêmement petits à mesure qu'ils sont rétropropagés dans le temps, rendant l'apprentissage des dépendances à long terme difficile.
*   **Exploding Gradient :** L'inverse du vanishing gradient, où les gradients deviennent extrêmement grands, entraînant des mises à jour de poids instables et des NaN. Le **Gradient Clipping** est une technique pour atténuer ce problème en limitant la norme des gradients.

Pour remédier aux problèmes de vanishing gradient, des architectures plus sophistiquées ont été développées :

*   **Long Short-Term Memory (LSTM) :** Une architecture de RNN qui utilise des "portes" (input, forget, output) pour contrôler le flux d'informations dans la cellule de mémoire. Cela permet aux LSTM de capturer des dépendances à long terme beaucoup plus efficacement que les RNN simples.
*   **Gated Recurrent Unit (GRU) :** Une version simplifiée du LSTM, avec moins de portes (reset, update) et donc moins de paramètres. Il offre des performances similaires aux LSTM dans de nombreux cas, tout en étant plus rapide à entraîner.

Les modèles **Seq2Seq (Sequence-to-Sequence)** sont utilisés pour des tâches où l'entrée et la sortie sont des séquences, comme la traduction automatique. Ils se composent de deux parties :

*   **Encoder :** Un RNN (LSTM ou GRU) qui lit la séquence d'entrée et la condense en un vecteur de contexte (état caché final).
*   **Decoder :** Un autre RNN qui prend le vecteur de contexte et génère la séquence de sortie, un élément à la fois.

Pour l'entraînement des modèles Seq2Seq :

*   **Teacher Forcing :** Une technique d'entraînement où la sortie réelle de l'étape précédente est utilisée comme entrée pour l'étape actuelle du décodeur, plutôt que la prédiction du décodeur. Cela accélère l'entraînement et stabilise la convergence.

Pour le décodage (génération de séquences) :

*   **Greedy Decoding :** À chaque étape, le décodeur choisit l'élément avec la probabilité la plus élevée comme prochaine sortie.
*   **Beam Search :** Une stratégie de recherche qui maintient plusieurs séquences candidates (le "faisceau") à chaque étape, explorant ainsi un espace de recherche plus large et produisant généralement des séquences de meilleure qualité que le décodage glouton.

### Préparation des Données

Le **Tatoeba English-French Dataset** (ou `fra-eng` dataset) est utilisé pour les tâches de modélisation de séquences et de traduction. La préparation des données pour les RNN est complexe et implique plusieurs étapes :

*   **Nettoyage :** Suppression des caractères spéciaux, conversion en minuscules, etc.
*   **Tokenisation :** Division des phrases en mots ou sous-mots (tokens).
*   **Vocabulaire :** Construction d'un vocabulaire unique à partir de tous les tokens. Ajout de tokens spéciaux : `SOS` (Start Of Sequence), `EOS` (End Of Sequence), `PAD` (Padding).
*   **Batching :** Regroupement des séquences en lots pour un traitement efficace par le GPU.
*   **Padding :** Remplissage des séquences plus courtes avec le token `PAD` pour qu'elles aient toutes la même longueur dans un lot.
*   **Masquage :** Utilisation de masques pour ignorer les tokens de padding lors du calcul de la perte et des métriques.

Un pipeline complet de préparation des données est essentiel pour entraîner efficacement les modèles de séquences.

### Modèles RNN, LSTM, GRU

Trois modèles de langage ont été implémentés :

*   **`RNNLanguageModel` :** Un RNN simple avec une couche d'embedding, une couche `nn.RNN` et une couche linéaire de sortie.
*   **`LSTMLanguageModel` :** Similaire au RNN, mais utilise une couche `nn.LSTM` pour une meilleure gestion des dépendances à long terme.
*   **`GRULanguageModel` :** Utilise une couche `nn.GRU`, offrant un compromis entre la complexité du LSTM et la simplicité du RNN.

### Comparaison des Modèles de Langage

Une comparaison des performances entre RNN, LSTM et GRU est effectuée sur les métriques suivantes :

*   **Accuracy / Perplexité :** Les LSTM et GRU devraient surpasser les RNN simples en termes de qualité de prédiction, surtout sur des séquences longues.
*   **Temps d'entraînement :** Les GRU sont généralement plus rapides à entraîner que les LSTM en raison de leur architecture simplifiée.
*   **Mémoire GPU :** Les GRU consomment moins de mémoire que les LSTM.
*   **Qualité des séquences générées :** Évaluation qualitative des séquences produites par chaque modèle.

Des tableaux comparatifs complets sont créés pour synthétiser ces résultats.

### Gradient Clipping

Le **Gradient Clipping** est une technique cruciale pour stabiliser l'entraînement des RNN, en particulier face aux problèmes d'exploding gradients. Une comparaison est faite entre l'entraînement avec et sans clipping, montrant l'impact sur la stabilité des gradients et la convergence du modèle.

### Modèle Seq2Seq

Un modèle Seq2Seq simplifié est implémenté avec un `Encoder` et un `Decoder` basés sur des GRU. L'architecture complète inclut :

*   **Encoder :** Prend la séquence d'entrée et produit un état caché final.
*   **Decoder :** Prend l'état caché de l'encodeur et génère la séquence de sortie, en utilisant potentiellement le **Teacher Forcing** pendant l'entraînement.

### Décodage

Deux stratégies de décodage sont comparées pour la génération de séquences :

*   **Greedy Decoding :** Sélectionne le token le plus probable à chaque étape. Simple mais peut manquer des séquences optimales.
*   **Beam Search (beam_width = 3) :** Maintient un faisceau de 3 séquences candidates à chaque étape, explorant un espace de recherche plus large et produisant généralement des traductions de meilleure qualité.

Les résultats de ces deux méthodes sont comparés qualitativement et quantitativement.

### Évaluation

Les modèles Seq2Seq sont évalués à l'aide de :

*   **BLEU Score (Bilingual Evaluation Understudy) :** Une métrique courante pour évaluer la qualité des traductions automatiques, comparant la traduction générée à une ou plusieurs traductions de référence.
*   **Perplexity :** Évalue la capacité du modèle à prédire la prochaine étape dans une séquence.

### Analyse Critique

*   **Comparaison RNN, LSTM, GRU, Seq2Seq :**
    *   **Mémoire :** Les RNN simples sont les moins gourmands, suivis par les GRU, puis les LSTM. Les Seq2Seq ajoutent une complexité supplémentaire.
    *   **Précision :** Les LSTM et GRU offrent une précision nettement supérieure aux RNN simples sur les tâches avec des dépendances à long terme. Les Seq2Seq sont les plus performants pour la traduction.
    *   **Coût de calcul :** Les RNN sont les plus rapides, suivis par les GRU, puis les LSTM. Les Seq2Seq sont les plus coûteux en raison de l'architecture encodeur-décodeur.
    *   **Qualité de génération :** Les LSTM/GRU produisent des séquences plus cohérentes et grammaticalement correctes que les RNN. Le Beam Search améliore considérablement la qualité des traductions Seq2Seq par rapport au Greedy Decoding.

### Réponse à la Question de Synthèse

Les réseaux de neurones récurrents (RNN) et leurs variantes, Long Short-Term Memory (LSTM) et Gated Recurrent Units (GRU), ainsi que les architectures Sequence-to-Sequence (Seq2Seq), représentent une avancée majeure dans le traitement des données séquentielles. Leur capacité à modéliser les dépendances temporelles et à maintenir un état interne, ou "mémoire", les distingue fondamentalement des MLP et des CNN, qui traitent les entrées de manière plus statique. Cependant, la complexité et l'efficacité de ces modèles varient considérablement, et leur application judicieuse dépend d'une compréhension approfondie de leurs mécanismes sous-jacents.

Les RNN simples, bien que conceptuellement élégants avec leur capacité à propager l'information à travers le temps, souffrent de limitations majeures, notamment les problèmes de **vanishing et exploding gradients** lors de la rétropropagation à travers le temps (BPTT). Le vanishing gradient rend difficile l'apprentissage des dépendances à long terme, car les informations des étapes passées lointaines s'estompent avant d'atteindre les couches actuelles. L'exploding gradient, à l'inverse, peut déstabiliser l'entraînement en provoquant des mises à jour de poids excessivement grandes. Le **Gradient Clipping** est une solution pratique pour atténuer ce dernier problème, mais il ne résout pas intrinsèquement le vanishing gradient.

C'est là que les architectures LSTM et GRU entrent en jeu. Les **LSTM** introduisent un mécanisme de "portes" (porte d'oubli, porte d'entrée, porte de sortie) qui régulent le flux d'informations dans une cellule de mémoire. Cette architecture permet aux LSTM de décider quelles informations conserver, quelles informations oublier et quelles informations exposer à la couche suivante. Cette capacité de gestion de la mémoire à long terme résout efficacement le problème du vanishing gradient, permettant aux modèles d'apprendre des dépendances sur des séquences beaucoup plus longues. Les **GRU** sont une alternative plus légère aux LSTM. Ils combinent la porte d'oubli et la porte d'entrée en une seule porte de mise à jour et fusionnent l'état caché et l'état de la cellule. Cette simplification réduit le nombre de paramètres et la complexité computationnelle, rendant les GRU plus rapides à entraîner tout en offrant des performances souvent comparables à celles des LSTM.

La préparation des données pour ces modèles est une étape cruciale et souvent complexe. Elle implique le **nettoyage** des textes, la **tokenisation** pour diviser les phrases en unités significatives, la construction d'un **vocabulaire** avec des tokens spéciaux comme `SOS`, `EOS` et `PAD`, et enfin le **batching** et le **padding** pour uniformiser la longueur des séquences au sein d'un lot. Le **masquage** est alors utilisé pour s'assurer que les tokens de padding n'influencent pas le calcul de la perte ou des métriques, garantissant ainsi que le modèle apprend uniquement des données réelles.

Les modèles **Seq2Seq** étendent l'idée des RNN pour des tâches de transformation de séquence à séquence, comme la traduction automatique. Ils se composent d'un **encodeur** qui lit la séquence d'entrée et la condense en un vecteur de contexte, et d'un **décodeur** qui utilise ce vecteur pour générer la séquence de sortie. L'entraînement de ces modèles bénéficie de techniques comme le **Teacher Forcing**, qui guide le décodeur avec les vraies sorties de l'étape précédente, accélérant la convergence. Pour la génération de séquences, le **Greedy Decoding** est simple mais peut produire des résultats sous-optimaux. Le **Beam Search**, en explorant plusieurs chemins de prédiction simultanément, offre une meilleure qualité de génération en considérant un espace de recherche plus large, bien qu'au prix d'une complexité computationnelle accrue.

En termes de comparaison, les LSTM et GRU surpassent les RNN simples en **précision** et en capacité à gérer les **dépendances à long terme**, ce qui est essentiel pour des tâches comme la modélisation de langage ou la traduction. Les GRU offrent un meilleur **coût de calcul** et une moindre **mémoire GPU** que les LSTM, les rendant attrayants pour des applications où les ressources sont limitées. Les modèles Seq2Seq, avec leur architecture encodeur-décodeur, sont les plus performants pour les tâches de traduction, mais sont également les plus **complexes computationnellement**. L'évaluation de ces modèles repose sur des métriques spécifiques comme la **Perplexité** pour les modèles de langage et le **BLEU Score** pour la traduction automatique, qui quantifient la qualité des prédictions et des générations de séquences.

## Question Transversale Finale

### « Comment le Deep Learning adapte-t-il ses architectures à la structure des données tabulaires, visuelles et séquentielles ? »

Le Deep Learning est un domaine en constante évolution, caractérisé par sa capacité à développer des architectures neuronales hautement spécialisées, conçues pour s'adapter intrinsèquement à la structure et aux propriétés uniques de différents types de données. Cette adaptabilité est la clé de son succès dans des domaines aussi variés que la classification de données tabulaires, la vision par ordinateur et le traitement du langage naturel. L'examen des architectures MLP, CNN, RNN, LSTM, GRU et Seq2Seq révèle comment le Deep Learning "pense" différemment pour chaque type de données, en exploitant leurs géométries, dépendances et représentations internes spécifiques.

Pour les **données tabulaires**, où chaque caractéristique est généralement indépendante et n'a pas de relation spatiale ou temporelle inhérente avec les autres, le **Multi-Layer Perceptron (MLP)** est l'architecture fondamentale. Un MLP traite chaque entrée comme une dimension distincte dans un espace de caractéristiques. Sa force réside dans sa capacité à apprendre des relations non linéaires complexes entre ces caractéristiques via ses couches cachées et ses fonctions d'activation. La **géométrie des données** tabulaires est plate et vectorielle, et le MLP est conçu pour transformer ces vecteurs d'entrée à travers une série de transformations linéaires et non linéaires. Les **dépendances spatiales** et **temporelles** sont absentes ou minimales, et le MLP n'a pas de mécanismes intégrés pour les gérer. Sa **représentation interne** est une série de transformations de caractéristiques, où chaque couche apprend des représentations de plus en plus abstraites des données d'entrée. La **capacité d'apprentissage** d'un MLP est universelle, capable d'approximer n'importe quelle fonction continue, mais sa **complexité computationnelle** et sa tendance au surapprentissage augmentent rapidement avec le nombre de caractéristiques et la profondeur du réseau. Ses **limites** apparaissent lorsque les données ont une structure spatiale ou temporelle que le MLP ne peut pas exploiter efficacement, comme les images ou les séquences.

Les **données visuelles**, telles que les images, possèdent une **géométrie des données** bidimensionnelle (ou tridimensionnelle pour les vidéos) avec des **dépendances spatiales** fortes : les pixels voisins sont fortement corrélés et les motifs significatifs sont locaux. Le **Convolutional Neural Network (CNN)** est l'architecture par excellence pour ces données. Les CNN exploitent la localité spatiale et le principe du **partage des poids** via des filtres convolutifs. Ces filtres apprennent à détecter des motifs locaux (bords, textures) qui sont pertinents quelle que soit leur position dans l'image, conférant au modèle une invariance aux translations. La **représentation interne** d'un CNN est une hiérarchie de cartes de caractéristiques, où les couches initiales détectent des caractéristiques de bas niveau et les couches plus profondes combinent ces caractéristiques pour former des représentations de plus haut niveau (parties d'objets, objets entiers). La **capacité d'apprentissage** des CNN est exceptionnelle pour la vision, permettant des performances de pointe en classification, détection et segmentation. Leur **complexité computationnelle** est gérable grâce au partage des poids et aux couches de pooling qui réduisent la dimensionnalité. Les **limites** des CNN traditionnels peuvent inclure une sensibilité aux rotations ou aux changements d'échelle importants, bien que des architectures plus avancées tentent de les atténuer.

Pour les **données séquentielles**, comme le texte ou les séries temporelles, la **géométrie des données** est unidimensionnelle et ordonnée, avec des **dépendances temporelles** cruciales : l'interprétation d'un élément dépend des éléments précédents. Les **Recurrent Neural Networks (RNN)** sont conçus pour cette structure. Ils maintiennent un état caché qui agit comme une "mémoire", permettant au réseau de traiter les éléments de la séquence un par un tout en conservant des informations sur le passé. Cependant, les RNN simples souffrent des problèmes de vanishing/exploding gradients, limitant leur capacité à capturer des dépendances à long terme. C'est pourquoi les **Long Short-Term Memory (LSTM)** et les **Gated Recurrent Units (GRU)** ont été développés. Ces architectures introduisent des mécanismes de "portes" qui régulent le flux d'informations dans la mémoire, résolvant efficacement les problèmes de gradient et permettant d'apprendre des dépendances sur des séquences beaucoup plus longues. La **représentation interne** de ces modèles est un état caché qui évolue au fil du temps, encodant le contexte de la séquence. Leur **capacité d'apprentissage** est excellente pour la modélisation de langage, la traduction automatique et d'autres tâches séquentielles. La **complexité computationnelle** des LSTM et GRU est plus élevée que celle des RNN simples en raison de leurs portes, mais ils sont beaucoup plus efficaces pour les dépendances à long terme. Les **limites** incluent une difficulté à traiter des séquences extrêmement longues et une incapacité à traiter les informations en parallèle, ce qui est un avantage des architectures basées sur l'attention (comme les Transformers) qui ont émergé plus récemment.

Enfin, les modèles **Seq2Seq** (souvent construits avec des LSTM ou GRU) sont une adaptation spécifique pour les tâches de transformation de séquence à séquence, comme la traduction. Ils se composent d'un encodeur qui condense la séquence d'entrée en un vecteur de contexte, et d'un décodeur qui génère la séquence de sortie à partir de ce contexte. Cette architecture est une réponse directe à la nécessité de mapper une séquence d'une longueur à une autre, potentiellement différente. Leur **représentation interne** est un vecteur de contexte qui encapsule l'information sémantique de la séquence d'entrée, que le décodeur utilise pour générer la sortie. Leur **capacité d'apprentissage** est inégalée pour la traduction automatique et la génération de texte. La **complexité computationnelle** est la plus élevée parmi les modèles récurrents en raison de la double architecture. Les **limites** incluent le "goulot d'étranglement" du vecteur de contexte unique pour des séquences très longues, ce qui a conduit au développement des mécanismes d'attention.

En conclusion, le Deep Learning s'adapte à la structure des données en concevant des architectures qui intègrent des hypothèses spécifiques sur la nature de ces données. Les MLP sont des transformateurs de vecteurs génériques, les CNN sont des détecteurs de motifs spatiaux, et les RNN/LSTM/GRU sont des modélisateurs de dépendances temporelles. Chaque architecture est une réponse ingénieuse aux défis posés par la **géométrie des données**, les **dépendances spatiales**, les **dépendances temporelles**, et la nécessité de construire des **représentations internes** efficaces, tout en gérant la **complexité computationnelle** et en repoussant les **limites** des approches précédentes.

## Références

[1] F. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization in the brain," *Psychological Review*, vol. 65, no. 6, pp. 386–408, 1958.
[2] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.
[3] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
[4] K. Cho et al., "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation," *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 1724-1734, 2014.
[5] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," *International Conference on Learning Representations (ICLR)*, 2015.
[6] T. B. D. W. Group, "Breast Cancer Wisconsin (Diagnostic) Dataset," *UCI Machine Learning Repository*, 1995. [Online]. Available: https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)
[7] Z. Xiao, K. Rasul, and R. Vollgraf, "Fashion-MNIST: a dataset of 28x28 grayscale images of 10 fashion categories," *arXiv preprint arXiv:1708.07747*, 2017.
[8] Tatoeba Project. (n.d.). *English-French Sentences*. [Online]. Available: https://tatoeba.org/en/downloads
