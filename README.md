# Déploiement de l'IA — quatre pipelines d'inférence pour ResNet-18

Ce projet déploie **un même modèle PyTorch** (ResNet-18 pré-entraîné sur ImageNet, avec une tête apprise
sur CIFAR-10) au moyen de **quatre pipelines d'inférence**, sur CPU et sur GPU, dans Google Colab. Il les
compare ensuite de façon expérimentale :

- **performances** : débit (images/s) et temps d'inférence (latence par lot et par image) ;
- **qualité** : précision Top-1 sur 50 images et accord des prédictions entre pipelines ;
- **énergie** : énergie par image et puissance moyenne, quand les compteurs matériels sont disponibles ;
- **stabilité** : au moins 3 exécutions indépendantes par pipeline (5 par défaut), avec moyenne, écart-type, min, max et coefficient de variation.

## Les quatre pipelines

| # | Notebook | Chaîne | Format intermédiaire | Runtime / compilateur | Matériel |
|---|---|---|---|---|---|
| 1 | [`01_cpu_torchscript.ipynb`](notebooks/01_cpu_torchscript.ipynb) | PyTorch → TorchScript → CPU | TorchScript (trace + freeze) | LibTorch (ATen / oneDNN) | CPU |
| 2 | [`02_cpu_openvino.ipynb`](notebooks/02_cpu_openvino.ipynb) | PyTorch → ONNX → OpenVINO → CPU | ONNX opset 17 → OpenVINO IR | OpenVINO Runtime | CPU |
| 3 | [`03_gpu_torchscript.ipynb`](notebooks/03_gpu_torchscript.ipynb) | PyTorch → TorchScript → CUDA | TorchScript (trace + freeze) | LibTorch (CUDA / cuDNN) | GPU T4 |
| 4 | [`04_gpu_tensorrt.ipynb`](notebooks/04_gpu_tensorrt.ipynb) | PyTorch → ONNX → TensorRT → CUDA | ONNX opset 17 → moteur `.plan` | TensorRT | GPU T4 |

Deux notebooks complètent les quatre pipelines :

- [`00_preparation.ipynb`](notebooks/00_preparation.ipynb) prépare une fois pour toutes ce que les pipelines
  partagent : les poids, les 50 images prétraitées, le graphe ONNX, les logits de référence, la configuration et un manifeste SHA-256 ;
- [`05_analyse_resultats.ipynb`](notebooks/05_analyse_resultats.ipynb) calcule les statistiques, trace les graphiques et compare
  les prédictions. Il génère aussi le rapport PDF.

## Organisation du dépôt

```
.
├── README.md
├── notebooks/
│   ├── 00_preparation.ipynb        # modèle, données, export ONNX, configuration commune
│   ├── 01_cpu_torchscript.ipynb    # pipeline 1
│   ├── 02_cpu_openvino.ipynb       # pipeline 2
│   ├── 03_gpu_torchscript.ipynb    # pipeline 3
│   ├── 04_gpu_tensorrt.ipynb       # pipeline 4
│   └── 05_analyse_resultats.ipynb  # statistiques, graphiques, rapport PDF
├── rapport/
│   └── Rapport_TP_Deploiement_IA.pdf
└── resultats/
    ├── bruts/                      # un JSON par exécution (mesures, prédictions, logits, environnement)
    ├── figures/                    # graphiques du rapport
    ├── statistiques.csv            # moyenne, écart-type, min, max, CV par pipeline et indicateur
    ├── mesures_par_execution.csv
    ├── accord_predictions.csv
    ├── config.json, manifest.json, preparation.json
    └── conclusions_readme.md
```

## Protocole expérimental

| Paramètre | Valeur |
|---|---|
| Modèle | ResNet-18 `IMAGENET1K_V1`, *backbone* gelé + tête linéaire 512 → 10 apprise sur 20 000 images CIFAR-10 |
| Images évaluées | 50 images du split de test CIFAR-10, 5 par classe, tirage stratifié (graine 2026) |
| Prétraitement | 32×32 → 224×224 (bilinéaire), normalisation ImageNet, fait **une seule fois** et partagé |
| Taille de lot | 10 (5 lots complets, aucun lot partiel) |
| Mesure | 2 passages d'échauffement, puis 10 passages chronométrés (500 inférences) par exécution |
| Répétitions | 5 exécutions indépendantes par pipeline, chacune dans un **processus Python neuf** |
| Précision numérique | FP32 partout (TF32 désactivé, BF16 interdit pour OpenVINO) |
| CPU | 2 threads d'inférence, un lot à la fois |
| Latence | du lot prétraité en RAM jusqu'aux logits en RAM, **copies hôte ↔ GPU incluses** |
| Énergie | compteur NVML (GPU) ou RAPL (CPU) ; « N/D » si le compteur est inaccessible, jamais estimée |

Tous les paramètres sont écrits dans `config.json` par le notebook 00, puis relus par chaque pipeline.
Avant chaque exécution, les empreintes SHA-256 des fichiers partagés sont vérifiées : les quatre pipelines
travaillent donc sur les mêmes poids et les mêmes images.

## Exécution sur Google Colab

1. Ouvrir chaque notebook dans Colab : **Fichier → Importer un notebook**, ou par le lien GitHub.
   Tous les notebooks utilisent le même dossier Drive : `MyDrive/TP_Deploiement_IA/`.
2. **`00_preparation`** — runtime **GPU T4**, à exécuter en entier une fois (≈ 5 min). Il télécharge CIFAR-10
   et les poids ImageNet, puis apprend la tête et écrit les fichiers partagés dans le Drive.
3. **`01_cpu_torchscript`** et **`02_cpu_openvino`** — runtime **CPU**. Les deux doivent tourner sur le
   même type de runtime, pour comparer les deux runtimes sur le même processeur.
4. **`03_gpu_torchscript`** et **`04_gpu_tensorrt`** — runtime **GPU T4**. TensorRT est installé
   automatiquement dans la version qui correspond à CUDA. Optionnel : `TRT_FP16 = True` dans le notebook 04
   ajoute un essai complémentaire en FP16.
5. **`05_analyse_resultats`** — n'importe quel runtime. Renseigner `AUTEURS`, puis tout exécuter. Le
   notebook produit les graphiques, les statistiques, le rapport PDF et une archive `livrables_depot.zip`.
6. Décompresser `livrables_depot.zip` à la racine du dépôt (elle contient `rapport/` et `resultats/`).
   Coller le contenu de `resultats/conclusions_readme.md` dans la section ci-dessous, puis faire le commit et le push.

> Les notebooks fonctionnent aussi hors de Colab : le dossier de travail est alors `./tp_data`.
> Les pipelines GPU demandent un GPU NVIDIA.

## Principales conclusions

- **CPU** : OpenVINO 30,7 img/s contre 20,1 img/s pour TorchScript (× 1,53).
- **GPU** : TensorRT 1 151,3 img/s contre 917,9 img/s pour TorchScript (× 1,25).
- **Prédictions** : Top-1 CPU · TorchScript 90 %, CPU · OpenVINO 90 %, GPU · TorchScript 90 %, GPU · TensorRT 90 %; prédictions identiques entre tous les pipelines.
- **Énergie (GPU, NVML)** : GPU · TorchScript 72,8 mJ/image, GPU · TensorRT 55,8 mJ/image. Énergie CPU : non disponible (RAPL inaccessible sous Colab).
- **Stabilité** : CV du débit CPU · TorchScript 2,1 %, CPU · OpenVINO 1,7 %, GPU · TorchScript 2,1 %, GPU · TensorRT 2,1 %.

L'analyse détaillée se trouve dans le [rapport technique](rapport/Rapport_TP_Deploiement_IA.pdf) : écarts de
débit et leur explication, latences, accord des prédictions, énergie, stabilité, compromis et limites.

## Limites connues

- Colab ne garantit pas le même processeur d'une session à l'autre. Le matériel réel de chaque exécution est
  enregistré dans les JSON et repris dans le rapport.
- Les compteurs RAPL du CPU sont en général inaccessibles dans la VM Colab : l'énergie n'est alors mesurée que pour les pipelines GPU (NVML, carte GPU seule).
- 50 images suffisent pour vérifier que les pipelines donnent les mêmes prédictions, mais le Top-1 a un
  intervalle de confiance large (environ ±12 points). Le rapport donne aussi la précision sur les 10 000
  images de test.
