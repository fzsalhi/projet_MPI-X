# Stencil 2D — Équation de la chaleur en MPI + OpenMP

Projet du cours IT389 « Langages du parallélisme » (ENSEIRB-MATMECA, parcours CISD).
Encadrant : Alexandre Denis.

**Binôme :** SALHI Fatima-Zahra — AREZQI Wiam

## Objectif

Paralléliser une simulation de la diffusion de la chaleur dans un solide 2D
(condition de Dirichlet : bords à température fixe). Le calcul itère jusqu'au
régime stationnaire, atteint quand l'écart entre deux itérations successives
est inférieur à ε en tout point.

Versions réalisées :

| Version | Fichier | Description |
|---|---|---|
| Séquentielle | `stencil_seq.c` | code fourni, mesure de référence en Gflop/s |
| MPI pure | `stencil_mpi.c` | décomposition de domaine, échange de halos |
| OpenMP | `stencil_omp.c` | parallélisation des boucles de calcul |
| Hybride | `stencil_hybrid.c` | MPI entre processus + OpenMP dans chaque processus |
| Recouvrement | `stencil_overlap.c` | communications non bloquantes recouvertes par le calcul |
| Bonus | `stencil_halo_n.c` | halos de largeur N, un échange toutes les N itérations |

> Adapter les noms de fichiers à ceux du dépôt.

## Arborescence

```
.
├── README.md
├── Makefile
├── src/            # sources C des différentes versions
├── scripts/        # scripts de lancement (salloc / mpirun) et de mesure
├── results/        # mesures brutes (.csv)
├── plots/          # courbes de performance et de scalabilité
└── rapport.pdf
```

## Compilation

Sur plafrim, charger d'abord les modules :

```bash
module avail mpi
module load <compilateur> <mpi>     # ex. OpenMPI 4 ou Intel MPI
```

Puis :

```bash
make            # compile toutes les versions
make clean
```

Ou à la main :

```bash
gcc   -O3        src/stencil_seq.c    -o stencil_seq
mpicc -O3        src/stencil_mpi.c    -o stencil_mpi
gcc   -O3 -fopenmp src/stencil_omp.c  -o stencil_omp
mpicc -O3 -fopenmp src/stencil_hybrid.c -o stencil_hybrid
```

## Exécution

### En local

```bash
./stencil_seq <taille>
mpirun -np 4 ./stencil_mpi <taille>
OMP_NUM_THREADS=4 ./stencil_omp <taille>
mpirun -np 2 -x OMP_NUM_THREADS=4 --bind-to none ./stencil_hybrid <taille>
```

Désactiver l'affichage de la matrice pour les grandes tailles.

### Sur plafrim (nœuds `mistral`, 20 cœurs par nœud)

MPI pure, un processus par cœur sur 4 nœuds :

```bash
salloc -p mistral -N 4 --exclusive mpirun --map-by core ./stencil_mpi <taille>
```

Hybride, 2 processus par nœud et 10 threads par processus :

```bash
salloc -p mistral -N 4 --exclusive \
  mpirun --map-by ppr:2:node --bind-to socket -x OMP_NUM_THREADS=10 \
  ./stencil_hybrid <taille>
```

Vérifier le placement :

```bash
salloc -p mistral -N 2 --exclusive mpirun --map-by ppr:2:node hostname
salloc -p mistral -N 2 --exclusive mpirun --map-by ppr:2:node --report-bindings ./stencil_hybrid <taille>
```

Les lignes de commande exactes utilisées pour chaque mesure sont dans `scripts/`.

## Choix d'implémentation

- **Décomposition :** grille de processus 2D avec `MPI_Dims_create` + `MPI_Cart_create`
  (`periods = {0, 0}`, car les bords sont fixes).
- **Voisins :** `MPI_Cart_shift` ; aux bords du domaine, le voisin vaut `MPI_PROC_NULL`,
  ce qui évite tout cas particulier dans le code.
- **Halos :** une ligne/colonne fantôme de chaque côté du bloc local.
  Lignes : `MPI_Type_contiguous` ; colonnes : `MPI_Type_vector`.
- **Échange :** `MPI_Sendrecv` (version MPI), `MPI_Isend`/`MPI_Irecv` + `MPI_Waitall`
  (version avec recouvrement : calcul de l'intérieur pendant les communications,
  puis des bords).
- **Convergence :** `MPI_Allreduce(..., MPI_MAX, ...)` sur l'écart local ;
  `reduction(max:...)` côté OpenMP ; `MPI_Iallreduce` avec une itération de retard
  dans la version avec recouvrement.
- **Threads :** `MPI_Init_thread` avec le niveau `MPI_THREAD_FUNNELED`
  (`MPI_THREAD_MULTIPLE` pour le thread de progression en bonus).

## Expériences

| Mesure | Version | Script | Résultat |
|---|---|---|---|
| Gflop/s selon la taille | séquentielle | `scripts/seq.sh` | `plots/seq_gflops.png` |
| Scalabilité forte et faible | MPI | `scripts/mpi_scaling.sh` | `plots/mpi_*.png` |
| Accélération | OpenMP | `scripts/omp.sh` | `plots/omp_speedup.png` |
| Processus/nœud × threads/processus | hybride | `scripts/hybrid.sh` | `plots/hybrid_*.png` |
| OpenMPI 4 vs Intel MPI | recouvrement | `scripts/overlap.sh` | `plots/overlap_*.png` |

Analyse et conclusions : voir `rapport.pdf`.

## Rendu

Archive `.tar.gz` contenant le rapport PDF et tout le code, avec les noms des deux
membres du binôme dans le nom du fichier et sur le rapport, à envoyer par e-mail à
l'encadrant avant la date indiquée dans le sujet.

```bash
tar czf stencil_NOM1_NOM2.tar.gz README.md Makefile src scripts results plots rapport.pdf
```