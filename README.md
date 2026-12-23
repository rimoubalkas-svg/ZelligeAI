# ZelligeAI

## Phase 7 · Atelier Streamlit · 87,5 %

Depuis D:\ZelligeAI, exécuter dans PowerShell

```powershell
powershell.exe -NoProfile -File .\start-zelligeai.ps1
```

Le lanceur réutilise le serveur existant ou recherche un port libre à partir de 8501. L’option -SansNavigateur affiche seulement l’adresse. Le service écoute sur 127.0.0.1. Les versions figurent dans requirements-app-lock.txt. Streamlit 1.55.0 utilise ici Pandas 2.3.3.

Les cinq pages donnent accès à la sélection de l’atelier, à la génération, à la comparaison par paires, aux mesures expérimentales et aux photographies créditées. Les liens Commons sont facultatifs et nécessitent une connexion si on les ouvre. Les modèles et visuels restent locaux. Les prompts sont utilisés sans traduction. Un style sélectionné ajoute son descriptif anglais.

Un pipeline SD 1.5 chargé à la demande conserve les adaptateurs E1 et E3. Un verrou protège chaque rendu et les deux appels successifs d’une comparaison. Les PNG et les paramètres JSON sont enregistrés dans outputs/app et accessibles aux sessions locales. La durée mesure l’appel synchronisé au pipeline hors chargement et sauvegarde. La comparaison personnalisée affiche les temps. Les scores CLIP sont réservés aux références déjà évaluées.

Les contrôles Streamlit se lancent avec `.\.venv\Scripts\python.exe tests/test_app.py`. Le test GPU facultatif tests/app_gpu.py génère trois images et doit être exécuté à part, serveur arrêté. Le contrôle navigateur tests/browser_app.cjs utilise Node et Edge locaux avec le numéro de port en argument.

## Phase 6 · Sélection finale validée à 75 %

Le profil équilibré retient **E1**, rang 4, alpha 4 et 500 étapes, à intensité 1,0. E3 est l’alternative si la généralisation ou les coûts deviennent prioritaires. Le [fichier de configuration](config/selected_model.yaml) référence les poids existants. Le chargement hors ligne a été testé avec 128 projections LoRA actives.

Consulter la [fiche modèle](outputs/evaluation/model_card.md), le [rapport](outputs/evaluation/rapport_evaluation.md), la [comparaison finale](outputs/evaluation/comparaison_finale.csv), le [classement](outputs/evaluation/classement.csv), la [sensibilité](outputs/evaluation/analyse_sensibilite.csv) et le [notebook](notebooks/06_model_selection.ipynb).

Pour recalculer les scores à partir des résultats présents et tester le chargement sans rendu, depuis la racine dans PowerShell

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe scripts/select_model.py
.\.venv\Scripts\python.exe tests/test_model_selection.py
```

## Phase 5 · Comparaison des rangs et des durées

Les six configurations sont validées. Consulter le [rapport](outputs/experiments/rapport.md), les [résultats détaillés](outputs/experiments/results.csv), la [galerie comparative](outputs/experiments/galerie.jpg) et les [prompts nouveaux](outputs/experiments/generalisation.jpg).

La commande PowerShell suivante depuis D:\ZelligeAI vérifie la présence d’un calcul en cours. Si aucun processus de la série ne tourne, elle démarre un processus Windows indépendant en arrière-plan. Les journaux horodatés .log et .err sont dans outputs/experiments. Une mise en veille peut prolonger le temps mesuré. Après un arrêt de Windows, relancer la même commande.

```powershell
powershell.exe -NoProfile -File .\scripts\continue_experiments.ps1
Get-Content -Raw -Encoding utf8 .\outputs\experiments\progress.json
```

Le lanceur scripts/run_experiments.py utilise exclusivement le Python de l’environnement existant via le script PowerShell. Il enchaîne les rangs sur un seul GPU. Les configurations config/e1.yaml à config/e6.yaml diffèrent uniquement par le rang, alpha et le nombre de mises à jour. Le cache de latents et de textes est celui de E1, vérifié contre les empreintes des 32 entrées d’entraînement. Le modèle est chargé localement.

Les trajectoires 4, 8 et 16 sont stockées respectivement dans outputs/E2, outputs/E4 et outputs/E6. Le rang 4 commence au checkpoint 500 de E1. Les deux autres rangs sont initialisés indépendamment et exportés à mi-parcours dans E3 et E5. Chaque série garde les checkpoints multiples de 100 et un fichier latest.pt pour les étapes intermédiaires. Le taux constant ne requiert aucun état de scheduler évolutif. La reprise restaure AdamW, les adaptateurs, le facteur FP16, la file des images et les deux générateurs de tirage. Les fichiers .pt sont locaux et lus avec weights_only=True.

Le [notebook](notebooks/05_experiments.ipynb) exploite les tableaux enregistrés. Pour recalculer uniquement les agrégats, les voisins visuels et les graphiques après génération, exécuter les commandes ci-dessous. Le premier script utilise les encodeurs CLIP locaux. Aucun des deux scripts ne déclenche d’entraînement.

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe scripts/compare_experiments.py
.\.venv\Scripts\python.exe tests/test_experiments.py
```

## Phase 4 · Première adaptation E1

E1 a été validée après 500 mises à jour et les tests appariés. Voir le [rapport](outputs/E1/rapport.md), les [douze paires](outputs/E1/comparaison_avant_apres.jpg), les [intensités](outputs/E1/intensite_lora.jpg) et le [tableau comparatif](outputs/E1/comparaison.csv). E1 gagne 0,245 point CLIP en moyenne, avec une hausse sur sept paires. La proximité avec les images d’entraînement augmente aussi. Les résultats détaillés sont conservés localement sur D.

Le protocole [E1](config/e1.yaml) réutilise les poids locaux SD 1.5 et les légendes du seul répertoire data/train. Les 32 latents sont échantillonnés une fois, sans augmentation. Les embeddings texte sont figés. Une empreinte des images, des légendes et des paramètres protège la réutilisation du cache. Le UNet gelé reste en FP16 et les adaptateurs entraînables en FP32. AdamW conserve un taux constant, sans préchauffage. Une étape correspond à quatre passages unitaires. Les cinq mises à jour du test de faisabilité sont incluses dans les 500.

Depuis la racine du projet, utiliser les commandes suivantes pour entraîner ou reprendre E1 puis produire les comparaisons.

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -u scripts/train_lora.py
.\.venv\Scripts\python.exe tests/test_lora.py --train
.\.venv\Scripts\python.exe scripts/evaluate_lora.py
.\.venv\Scripts\python.exe tests/test_lora.py
```

La reprise utilise le dernier fichier checkpoint-*.pt complet de outputs/E1. Le travail après ce point est recalculé. Les checkpoints conservent les poids LoRA, les moments AdamW, le facteur de mise à l’échelle FP16, les tirages aléatoires, la file d’indices et les mesures. Réserver le checkpoint 500 pour une possible continuation à rang 4. Le code actuel est limité à E1 et vérifie la configuration. Un changement de rang exigerait une nouvelle initialisation.

Le fichier models/lora/E1/pytorch_lora_weights.safetensors contient uniquement les adaptateurs du UNet. Le script d’évaluation vérifie que la configuration PNDM correspond à la référence et réutilise scripts/score_baseline.py avec l’option --e1. La prévisualisation à intensité 1 reprend le résultat apparié du premier prompt avec la graine 42. Les deux prompts supplémentaires sont exclus des moyennes. Le [notebook](notebooks/04_first_lora.ipynb) lit les journaux sans relancer le GPU.

## Phase 3 · Référence sans LoRA validée

Les [12 images](outputs/baseline/galerie.jpg), [mesures](outputs/baseline/results.csv), [observations](outputs/baseline/rapport.md) et [notebook](notebooks/03_baseline.ipynb) sont disponibles localement.

La configuration [baseline.yaml](config/baseline.yaml) fixe les prompts et les paramètres à reprendre pour les comparaisons. Les modèles FP16 sont dans models/sd15. La commande de téléchargement reprend les fichiers manquants si nécessaire. Elle est inutile pour une exécution hors ligne avec les poids déjà présents.

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe scripts/baseline.py
.\.venv\Scripts\python.exe scripts/gallery_baseline.py
.\.venv\Scripts\python.exe scripts/score_baseline.py
.\.venv\Scripts\python.exe tests/baseline_check.py
```

Le générateur vérifie les empreintes et réutilise les sorties existantes. Le mode normal transfère les composants à la demande entre RAM et GPU. En cas de mémoire insuffisante, l’option --sequential active un transfert plus fin et le décodage par tuiles. Pour reconstituer les poids manquants sur une nouvelle installation, utiliser scripts/download_sd.py et scripts/clip_projection.py après chargement de env.ps1. scripts/check_clip.py effectue une vérification ponctuelle en ligne. Les mesures de génération et le calcul des scores fonctionnent hors ligne.

## Phase 2 · Dataset

Phase validée à 25 %. Les 40 versions Commons de 1 280 pixels de large ont suffi aux cadrages 512 × 512. La collecte pleine résolution a été arrêtée sur décision de l’utilisatrice. Les 16 originaux déjà disponibles sont conservés avec leurs empreintes dans data/originaux.csv. Aucune collecte supplémentaire n’est nécessaire. Les URL originales et les licences restent dans data/metadata.csv.

Consulter [la galerie](data/galerie.jpg), [le rapport de nettoyage](data/nettoyage.md), [les crédits](data/ATTRIBUTIONS.md) et [le notebook](notebooks/02_dataset_analysis.ipynb). Les fichiers sous data sont locaux et ignorés par Git. Pour transférer le dataset, conserver les crédits avec les images. Les URL et les licences de chaque photographie figurent dans data/metadata.csv.

Les PNG sont répartis dans data/train et data/test. Chaque metadata.jsonl associe file_name à text. Le concept commun zellige_moroccan est une chaîne de caractères. Aucun jeton n'a été ajouté au modèle.

La phase 2 ajoute datasets 3.6.0 à l’environnement existant. Le nouvel instantané requirements-dataset-lock.txt inclut les dépendances transitives compatibles, dont fsspec 2025.3.0. Pour reproduire cet environnement depuis celui de la phase 1, utiliser `.\.venv\Scripts\python.exe -m pip install -r requirements-dataset-lock.txt --extra-index-url https://download.pytorch.org/whl/cu126`.

### Contrôles depuis la racine

```powershell
. .\scripts\env.ps1
.\.venv\Scripts\python.exe -X utf8 scripts/analysis_dataset.py
.\.venv\Scripts\python.exe -X utf8 tests/dataset_check.py
.\.venv\Scripts\python.exe -X utf8 scripts/verify_sources.py
```

La dernière commande interroge Commons. Les deux premières commandes Python fonctionnent hors ligne. Le notebook exploite les tableaux et les graphiques déjà produits. Les deux ensembles peuvent être chargés séparément avec le constructeur imagefolder comme dans tests/dataset_check.py. Ne pas charger tout data car il contient aussi la galerie et les documents de travail.

### Reproduction des cadrages

Conserver data/review/sources.json et preview.json avec config/captions.txt. Les identifiants numériques de sélection sont des positions dans cet instantané. Une nouvelle recherche ne garantit pas leur ordre. Les identifiants Commons stables figurent dans la colonne id du CSV. scripts/collect.py a servi à la recherche initiale et scripts/openverse.py à la recherche complémentaire.

Pour reprendre l’archivage pleine résolution, lancer `.\.venv\Scripts\python.exe scripts/archive.py fetch`. Sans argument, le script vérifie les dimensions et les empreintes Commons puis actualise data/originaux.csv. Les PNG validés proviennent des versions Commons large*.jpg conservées dans data/raw. Les autres fichiers JPG portent le numéro de la photo et constituent une archive distincte. L’archivage ne modifie ni les PNG ni leur répartition.

Relancer scripts/dataset.py sans option pour prévisualiser data/review/crops.jpg. L’argument publish régénère les images et métadonnées après validation visuelle. Relancer ensuite les contrôles et l’analyse. Seules les photographies de la sélection doivent être présentes dans train et test.

Adaptation de Stable Diffusion au zellige marocain par LoRA. Projet académique EMSI, filière Intelligence Artificielle et Structures de Données.

## Phase 1 · Environnement

Le modèle retenu est [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). La phase 3 a confirmé que la génération en 512 × 512 fonctionne sur la RTX 2050.

La machine possède un Intel Core i7-13620H et une RTX 2050 de 4 Gio. Le pilote 576.02 annonce CUDA 12.9. La distribution PyTorch sélectionnée embarque le runtime CUDA 12.6. Le compilateur nvcc est absent du PATH et les tests utilisent des opérations précompilées.

### Reproduire sous Windows x64

Exécuter depuis la racine dans PowerShell. Vérifier que python désigne Python 3.11.9. Sur la machine initiale, le lanceur py sélectionne Python 3.13. Les commandes utilisent directement le Python de l’environnement pour éviter toute ambiguïté.

```powershell
python --version
. .\scripts\env.ps1
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchvision==0.23.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\diagnostic.py
```

Sur une installation existante, relancer seulement env.ps1 par chargement dans la session puis les deux dernières commandes. Les caches du projet restent sous .cache sur D. Vérifier le disque cible avant tout téléchargement de poids.

Le diagnostic écrit docs/environment.json. Il relève la RAM, l’espace libre, les versions, le GPU et sa mémoire disponible à l’instant de la mesure. Il importe le pipeline Diffusers et CLIP sans accéder aux poids. Un pas AdamW sur une couche linéaire synthétique de rang LoRA 4 contrôle le gel du modèle de base et la modification effective des adaptateurs. Vérifier que le périphérique indiqué commence par cuda pour valider le GPU.

### Accès au dépôt

Si Git signale « dubious ownership » depuis le compte Windows, utiliser depuis ce projet `git -c safe.directory=D:/ZelligeAI status`. Cette exception est limitée à la commande et au dossier initialisé par le terminal isolé.

### Stratégie de calcul

Avec 4 Gio, les activations du réseau de débruitage et les autres composants laissent peu de marge pour la rétropropagation. Le test synthétique ne permet pas de conclure sur la mémoire maximale de Stable Diffusion. Pour la référence locale, prévoir FP16, une image à la fois et le déchargement de composants vers le CPU. Tester un lot réel avant de lancer une série.

Ouvrir notebooks/01_colab.ipynb dans [Google Colab](https://colab.research.google.com/) via le menu Fichier, puis importer le notebook et choisir un GPU gratuit si disponible. Les cellules vérifient l’environnement distant et réalisent le test LoRA. Le GPU attribué et sa mémoire peuvent varier. Prévoir de conserver les sorties avant la fin de chaque session.

### Organisation et protocole

- config/project.yaml définit le modèle et les couples [rang, étapes] pour E1 à E6. Les valeurs de seed, de précision et de lot sont des choix initiaux.
- data/raw, data/train et data/test accueilleront les sources autorisées et les groupes de 32 et 8 images. Conserver les attributions avant toute transformation.
- src/zelligeai et scripts accueilleront le traitement, la génération et l’entraînement.
- models et outputs sont réservés aux adaptateurs, sorties et mesures. Les fichiers volumineux restent hors Git.
- app, tests et docs sont destinés à Streamlit, aux contrôles et à la documentation.

Les phases suivantes couvriront les expériences complémentaires, l’évaluation, l’application puis les tests et la soutenance. Comparer les générations à prompts et graines identiques et consigner les coûts sur un même GPU.
