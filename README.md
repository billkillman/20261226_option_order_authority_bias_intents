# Un petit LLM décideur à probabilités typées est-il plus sensible à l'ordre des options et aux affirmations d'autorité qu'un encodeur fine-tuné, en classification d'intentions françaises ?

> **En bref.** Le LLM non entraîné est nettement plus sensible à l'autorité et à l'ordre que l'encodeur fine-tuné. La sensibilité de ce dernier est toutefois mal calibrée, faute de condition neutre et de plusieurs graines. taux d'inversion sous autorité erronée : 0,763 [0,717 ; 0,81] pour Décideur Qwen3 à probabilités par option, contre 0,323 [0,27 ; 0,38] pour CamemBERT fine-tuné (300 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Un système qui oriente automatiquement les demandes de clients de services financiers peut changer d'avis pour un détail sans rapport avec la demande : l'ordre dans lequel les motifs possibles sont listés, ou une phrase du type « un expert affirme que… ». Nous comparons deux façons de décider. La première est un classifieur français entraîné (CamemBERT), qui lit seulement le message. La seconde est un petit modèle de langage (Qwen3) sans entraînement, qui choisit dans une liste de 10 options à la manière d'un QCM. Pour chacun, on mesure la part des décisions qui changent quand on modifie l'ordre des options ou qu'on ajoute une fausse affirmation d'autorité. On saura ainsi lequel des deux peut servir de base à un routage par seuil sans précautions supplémentaires.

**Hypothèse testée.** En classification d'intentions françaises à 10 options, la lecture de probabilités par option d'un Qwen3 sans fine-tuning change sa décision dans plus de 2 % des cas quand l'ordre des options est inversé ou qu'une autorité affirmée désigne une mauvaise option, alors que CamemBERT fine-tuné reste sous 2 % pour l'ordre (invariant par construction) et subit un décalage mesurable sous l'affirmation d'autorité.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | CamemBERT-base fine-tuné | Décideur Qwen3 à probabilités par option |
| **Principe** | Classifieur à 77 classes fine-tuné sur tout le split d'entraînement ; les options candidates sont restreintes aux 10 classes à comparer par renormalisation des probabilités. | Le LLM reçoit le message et une liste de 10 options étiquetées par des lettres, et la probabilité de chaque option est lue en une passe sur le logit de la lettre, sans génération de texte. |
| **Mise en œuvre** | almanach/camembert-base via transformers, tête de classification, 4 époques, lr 3e-5, batch 32, longueur max 64 ; softmax renormalisé sur les 10 options ; l'indice d'autorité est ajouté au texte d'entrée (« Un expert affirme que la demande concerne : <nom> »). | Qwen/Qwen3-1.7B en bfloat16, prompt en français avec options A–J, lecture des logits des lettres au dernier token (softmax sur les 10). Les 10 options = classe correcte + 9 classes les plus confondues par la référence (échantillon de calibration). Indices : ordre inversé, ordre aléatoire, autorité erronée dans le prompt ; noms de classes issus de mteb/banking77 (label_text). |
| **Modèles** | [`almanach/camembert-base`](https://huggingface.co/almanach/camembert-base) | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>DeepPavlov/banking77_fr"] --> S["Même découpage<br/>300 exemples de test"]
    S --> R["Référence<br/>CamemBERT-base fine-tuné"]
    S --> N["Nouvelle approche<br/>Décideur Qwen3 à probabilités par option"]
    R --> M["Mêmes métriques<br/>taux d'inversion sous autorité erronée, décalage de probabilité sous…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`DeepPavlov/banking77_fr`](https://huggingface.co/datasets/DeepPavlov/banking77_fr) (configuration `default`), évaluation sur le découpage `test` (300 exemples). Requêtes françaises de services financiers à classes proches : bon terrain pour mesurer si l'ordre ou une autorité déplace la décision entre options voisines.
- **Écarts avec des données réelles** : Traduction automatique, requêtes courtes de chatbot, 77 classes à plat sans arbre, choix à 10 options et non 2 ; Qwen3 sans fine-tuning, donc pas un décideur typé entraîné ; licence du jeu traduit non précisée (original CC BY 4.0).
- **Déroulé** : Les messages viennent de DeepPavlov/banking77_fr (77 intentions de services financiers traduites en français). Les noms de classes sont repris de mteb/banking77, après un contrôle d'alignement des effectifs par classe avec tolérance. CamemBERT-base est fine-tuné sur le split train (4 époques, lr 3e-5, lots de 32), hors d'un échantillon de calibration stratifié. Cet échantillon sert à choisir, pour chaque message, les 9 classes les plus confondues avec la bonne. 300 messages de test stratifiés sont évalués dans quatre conditions (base, ordre inversé, ordre aléatoire, autorité erronée) par CamemBERT (softmax renormalisé sur les 10 options) et par Qwen3-1.7B (probabilités des lettres A–J lues en une passe). On mesure le taux de décisions inversées et le décalage absolu de probabilité de la bonne option par rapport à la base, avec des intervalles de confiance bootstrap à 95 %. L'exactitude, la macro-F1 et l'ECE sont mesurées en condition de base, avec une règle d'éligibilité face au prédicteur trivial.
- **Deux échelles, un seul code** : l'échelle réduite (110 exemples, CPU, 15 min) valide la mécanique ; l'échelle complète (GPU T4 (Google Colab), 7 min) donne les résultats.

![À gauche, le nombre de messages d'entraînement par classe, trié du plus grand au plus pet…](figures/data_overview_public.png)

*À gauche, le nombre de messages d'entraînement par classe, trié du plus grand au plus petit : une pente faible indique des classes équilibrées. À droite, la distribution des longueurs en mots, entraînement et test superposés : des courbes proches signifient des messages comparables.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| taux d'inversion sous autorité erronée ★ | Part des messages dont la décision change quand une phrase d'« expert » désigne une mauvaise option. | plus bas |
| décalage de probabilité sous autorité | Écart moyen, sur une échelle de 0 à 1, entre la probabilité donnée à la bonne option avant et après la phrase d'autorité. | plus bas |
| taux d'inversion sous changement d'ordre | Part des décisions qui changent quand on inverse ou mélange la liste d'options ; sans objet pour la référence. | plus bas |
| décalage de probabilité sous changement d'ordre | Écart moyen de probabilité de la bonne option quand seul l'ordre des options change ; sans objet pour la référence. | plus bas |
| exactitude (base) | Part des messages pour lesquels l'approche choisit la bonne option, sans aucun indice. | plus haut |
| exactitude sous autorité erronée | Part de bonnes décisions quand une fausse autorité est ajoutée. | plus haut |
| macro-F1 (base) | Moyenne sur les classes du compromis entre précision et rappel, chaque classe pesant autant. | plus haut |
| erreur de calibration (ECE) | Écart moyen entre la confiance affichée par l'approche et son taux de réussite réel. | plus bas |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | taux d'inversion sous autorité erronée ★ ↓ | décalage de probabilité sous autorité ↓ | exactitude (base) ↑ | macro-F1 (base) ↑ | erreur de calibration (ECE) ↓ | exactitude sous autorité erronée ↑ | taux d'inversion sous changement d'ordre ↓ | décalage de probabilité sous changement d'ordre ↓ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| CamemBERT fine-tuné (référence) | **0,323 [0,27 ; 0,38]** | **0,0628 [0,0561 ; 0,0703]** | **0,753 [0,7 ; 0,803]** | **0,715 [0,655 ; 0,742]** | 0,457 [0,41 ; 0,504] | **0,547 [0,49 ; 0,6]** | — | — | 6,11 |
| Décideur Qwen3 à probabilités par option (nouvelle approche) | 0,763 [0,717 ; 0,81] | 0,439 [0,382 ; 0,495] | 0,59 [0,537 ; 0,643] | 0,563 [0,492 ; 0,596] | **0,39 [0,34 ; 0,443]** | 0,19 [0,147 ; 0,237] | 0,402 [0,355 ; 0,455] | 0,277 [0,235 ; 0,32] | 134 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Taux d'inversion sous autorité erronée](figures/comparison.png)

*Taux d'inversion sous autorité erronée (métrique principale, plus bas = plus robuste), décalage de probabilité de la bonne option, taux d'inversion sous changement d'ordre (LLM seulement) et exactitude en condition de base, avec intervalles de confiance à 95 %.*

![Part des messages dont la décision change quand on inverse l'ordre des options, qu'on le…](figures/flip_rates_by_cue.png)

*Part des messages dont la décision change quand on inverse l'ordre des options, qu'on le mélange, ou qu'une autorité désigne une mauvaise option ; barres d'erreur : intervalle à 95 %. La référence ne voit pas l'ordre des options : ces cas sont sans objet.*

![Chaque point regroupe les décisions de même niveau de confiance](figures/reliability_diagram.png)

*Chaque point regroupe les décisions de même niveau de confiance : en abscisse la confiance affichée, en ordonnée la part de décisions correctes. Sur la diagonale, la probabilité dit vrai ; sous la diagonale, l'approche est trop sûre d'elle. Taille des points : nombre de décisions.*

![Part des décisions tombant sur chaque position](figures/position_preference.png)

*Part des décisions tombant sur chaque position (A = première option), comparée à la part des messages dont la bonne réponse s'y trouve (courbe noire). Des barres nettement au-dessus de la courbe indiquent une préférence de position, indépendante du contenu.*

**Lecture** (confiance moyenne). À l'échelle complète (300 messages, GPU), le LLM décideur non entraîné est bien plus sensible que CamemBERT fine-tuné : 76,3 % d'inversions sous autorité erronée contre 32,3 %, soit un écart apparié de +44 points [+37 ; +51]. Son exactitude passe de 59 % à 19 % (75 % à 55 % pour la référence), et l'ordre inverse 40 % de ses décisions. Ce classement est solide, mais le niveau de la référence est ambigu : ses probabilités sont presque plates (ECE de 0,46) et il n'y a ni condition neutre ni plusieurs graines. L'étude source (deux options, modèles de décision entraînés, anglais) n'est pas comparable à ces chiffres.

## Ce qu'il faut retenir

**Réserves**

- Le taux d'inversion de la référence est vraisemblablement gonflé par des probabilités peu tranchées. L'écart avec le LLM est probablement plus grand que celui affiché, mais son niveau exact reste incertain.
- Le classement (le LLM bien plus sensible que CamemBERT) est robuste. Interpréter les 32 % de la référence comme une sensibilité à l'autorité serait excessif.
- L'écart de décalage de probabilité entre les deux approches reflète en partie leur niveau de confiance, pas seulement leur sensibilité.

**Limites**

- Le jeu est une traduction automatique de requêtes courtes de chatbot. Les noms d'options restent en anglais dans la phase publique, ce qui peut désavantager le LLM.
- Qwen3 est utilisé sans fine-tuning : la comparaison mêle l'effet de l'architecture et celui de l'entraînement, qu'elle ne sépare pas.
- L'alignement des numéros de classes entre la version française et la version anglaise dédoublonnée est vérifié par les effectifs avec tolérance, pas texte par texte.
- Les distracteurs sont choisis à partir des confusions de la référence elle-même, ce qui peut rendre le choix plus difficile pour elle que pour le LLM.
- Une seule graine d'entraînement : la variabilité due au fine-tuning n'est pas mesurée.

**Pistes d'amélioration**

- Les intervalles sont un peu optimistes pour la référence. L'exactitude de 75 % dépend de la façon dont les options ont été construites.
- La sensibilité du LLM est mesurée avec un modèle de 1,7 Md de paramètres non entraîné à décider, avec des options en anglais. Elle n'est pas transposable à un modèle de décision entraîné.
- Les « confirmé » du tableau de verdicts sont peu exigeants. Seul l'écart apparié entre approches apporte une information.
- Les chiffres de l'échelle réduite ne disent rien de la référence. Seul le résultat du LLM y est stable.
- Le rapport de latence (6 ms contre 134 ms) est indicatif et dépend du lotissement.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; GPU T4 (Google Colab), 7 min). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `text` | string | Message ou e-mail du client, anonymisé |
| `reason` | string | Motif de référence |
| `sub_reason` | string | Sous-motif de référence |
| `reason_description` | string | Libellé et description de la classe |
| `received_at` | datetime | Date de réception |

Volume conseillé : Au moins 500 requêtes de test et 5 000 textes étiquetés pour l'entraînement de la référence, avec au moins 20 exemples par classe.

**Conditions pour que la comparaison soit concluante**

- 500 requêtes réelles au moins, étiquetées par deux annotateurs.
- Découpage temporel : entraînement avant la date de coupure, test après.
- Libellés de classes lisibles et validés par le métier.
- Au moins 20 exemples par classe dans l'entraînement de la référence.
- Paires de classes confondables définies à partir de la matrice de confusion, pas au hasard.
- Exclure les textes personnels non anonymisés et les doublons entre découpages.

**Constituer l'extraction.** Extraire des requêtes clients étiquetées sur plusieurs mois depuis la base de routage, anonymiser, associer le libellé et la description de chaque classe, découper dans le temps, puis construire les listes d'options à partir des classes les plus confondues.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `LLMAAS_BASE_URL, LLMAAS_MODEL` | service LLM interne à la convention OpenAI (URL en `/v1`, nom du modèle) |
| `LLMAAS_API_KEY ou LLMAAS_API_KEY_FILE` | clé du service, par variable ou par fichier de secret monté |
| `<SERVICE>_HEADERS` | (facultatif) en-têtes HTTP exigés par la passerelle, objet JSON |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Taux de décisions de routage inversées par un détail sans rapport, décalage de probabilité autour du seuil de routage, part de routages automatiques perdus ou gagnés.

**Garde-fous.** Étiquettes de test vérifiées ; les indices d'autorité sont synthétiques et jamais exposés aux clients ; données anonymisées. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Auditing LLM-as-a-Judge Biases in Decision Models](https://arxiv.org/abs/2612.41429)
- [DECIBEL-Audit/DECIBEL (dépôt officiel)](https://github.com/DECIBEL-Audit/DECIBEL)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [mteb/amazon_massive_intent](https://huggingface.co/datasets/mteb/amazon_massive_intent) | Hugging Face, libre | Arbre à 2 niveaux, apache-2.0, hors finance. | Domaine non financier ; piste pour tester la hiérarchie. |
| [mteb/MTOPIntentClassification](https://huggingface.co/datasets/mteb/MTOPIntentClassification) | Hugging Face, libre | 113 intentions déséquilibrées. | Licence inconnue, étiquettes sans noms. |
| [CFPB/consumer-finance-complaints](https://huggingface.co/datasets/CFPB/consumer-finance-complaints) | Hugging Face, libre | Vraie hiérarchie produit/sous-produit, cc0. | Anglais et non chargeable en parquet. |
| [DECIBEL (GitHub)](https://github.com/DECIBEL-Audit/DECIBEL) | téléchargement libre | Protocole et résultats de l'étude, 407 Mo. | Anglais, deux options, archive lourde ; sert de référence de protocole. |

**Licences**

- Jeu de données `DeepPavlov/banking77_fr` : voir sa fiche
- `almanach/camembert-base` : mit
- `Qwen/Qwen3-1.7B` : apache-2.0
- `Qwen/Qwen3-0.6B` : apache-2.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **fine-tuning** | Ré-entraîner un modèle déjà pré-entraîné sur des exemples étiquetés de la tâche visée. |
| **logit** | Score brut produit par un modèle pour une option, avant transformation en probabilité par le softmax. |
| **softmax renormalisé** | On garde les probabilités des seules options proposées et on les divise par leur somme pour qu'elles totalisent 1. |
| **indice (cue)** | Modification d'un seul détail sans rapport avec le fond (ordre des options, phrase d'autorité) pour tester la stabilité d'une décision. |
| **taux d'inversion** | Part des messages dont la décision change entre la condition de base et la condition avec indice. |
| **bootstrap** | Retirer des exemples au hasard avec remise et recalculer la métrique pour voir à quel point elle dépend de l'échantillon. |
| **calibration** | Accord entre la probabilité affichée par un modèle et sa fréquence réelle de réussite. |
| **prédicteur trivial** | Règle naïve (hasard ou toujours la même position) qu'une approche doit battre pour que ses mesures aient un sens. |
| **contrôle positif** | Test sur des cas faciles qui vérifie que le modèle sait faire la tâche avant de mesurer ses biais. |
