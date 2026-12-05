
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#define STENCIL_SIZE 30

typedef float stencil_t;

/** conduction coeff used in computation */
static const stencil_t alpha = 0.02;

/** threshold for convergence */
static const stencil_t epsilon = 0.0001;

/** max number of steps */
static const int stencil_max_steps = 100000;

static stencil_t*restrict values = NULL;
static stencil_t*restrict prev_values = NULL;

static int size_x = STENCIL_SIZE;
static int size_y = STENCIL_SIZE;

static int rank, nprocs;
static int local_y, start_y;
static int north, south;

static void mpi_setup(void)
{
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (nprocs > size_y - 2)
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

    int base = (size_y - 2) / nprocs;
    int remainder = (size_y - 2) % nprocs;

    local_y = base + (rank < remainder);

    start_y = 1 + rank * base +
              (rank < remainder ? rank : remainder);

    north = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    south = (rank == nprocs - 1) ? MPI_PROC_NULL : rank + 1;
}

/** init stencil values to 0, borders to non-zero */
static void stencil_init(void)
{
    size_t count = (size_t)size_x * (local_y + 2);

    values = calloc(count, sizeof(stencil_t));
    prev_values = calloc(count, sizeof(stencil_t));

    if (!values || !prev_values)
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

    if (rank == 0)
    {
        for (int x = 0; x < size_x; x++)
            values[x] = x;
    }

    if (rank == nprocs - 1)
    {
        for (int x = 0; x < size_x; x++)
            values[x + size_x * (local_y + 1)] =
                size_x - x - 1;
    }

    for (int y = 0; y < local_y + 2; y++)
    {
        int global_y = start_y + y - 1;

        values[size_x * y] = global_y;

        values[size_x - 1 + size_x * y] =
            size_y - global_y - 1;
    }

    memcpy(prev_values, values, count * sizeof(stencil_t));
}

static void exchange_halos(stencil_t *grid)
{
    MPI_Sendrecv(
        &grid[size_x], size_x, MPI_FLOAT, north, 0,
        &grid[size_x * (local_y + 1)], size_x, MPI_FLOAT, south, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );

    MPI_Sendrecv(
        &grid[size_x * local_y], size_x, MPI_FLOAT, south, 1,
        &grid[0], size_x, MPI_FLOAT, north, 1,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );
}

static void stencil_free(void)
{
  free(values);
  free(prev_values);
}

/** display a (part of) the stencil values */
static void stencil_display(stencil_t *values, int x0, int x1, int y0, int y1){
  int x, y;
  for(y = y0; y <= y1; y++)
    {
      for(x = x0; x <= x1; x++)
        {
          printf("%8.5g ", values[x + size_x * y]);
        }
      printf("\n");
    }
}

static void stencil_save(stencil_t *values){
  const char*filename = "stencil.pgm";
  fprintf(stderr, "# saving to file %s...\n", filename);
  FILE*fp = fopen(filename, "wb");
  if(!fp)
    {
      perror("Failed to open file");
    }
  fprintf(fp, "P5\n%d %d\n255\n", size_x, size_y);
  const stencil_t dynamic_range = (size_x > size_y) ? size_x : size_y;
  int x, y;
  for(y = 0; y < size_y; y++)
    {
      for(x = 0; x < size_x; x++)
        {
          uint8_t gray = (uint8_t)( 255.0 * (values[x + size_x * y] / dynamic_range));
          fwrite(&gray, sizeof(uint8_t), 1, fp);
        }
    }
  fclose(fp);
}

/** compute the next stencil step, return 1 if computation has converged */
static int stencil_step(void)
{
    int convergence = 1;

    stencil_t*tmp = prev_values;
    prev_values = values;
    values = tmp;

    exchange_halos(prev_values);

    int x, y;

    for(y = 1; y <= local_y; y++)
    {
        for(x = 1; x < size_x - 1; x++)
        {
            values[x + size_x * y] =
                alpha * (prev_values[x - 1 + size_x * y] +
                         prev_values[x + 1 + size_x * y] +
                         prev_values[x + size_x * (y - 1)] +
                         prev_values[x + size_x * (y + 1)]) +
                (1.0 - 4.0 * alpha) * prev_values[x + size_x * y];

            const int c = (fabs(prev_values[x + size_x * y] -
                                values[x + size_x * y]) <= epsilon);

            convergence &= c;
        }
    }

    return convergence;
}

static stencil_t *gather_results(void)
{
    stencil_t *global = NULL;

    int counts[nprocs];
    int displs[nprocs];

    int base = (size_y - 2) / nprocs;
    int remainder = (size_y - 2) % nprocs;

    int offset = size_x;

    for (int i = 0; i < nprocs; i++)
    {
        counts[i] = (base + (i < remainder)) * size_x;
        displs[i] = offset;
        offset += counts[i];
    }

    if (rank == 0)
    {
        global = malloc((size_t)size_x * size_y * sizeof(stencil_t));

        if (!global)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

        for (int x = 0; x < size_x; x++)
        {
            global[x] = x;
            global[x + size_x * (size_y - 1)] =
                size_x - x - 1;
        }

        global[size_x - 1] = size_y - 1;
        global[size_x * (size_y - 1)] = size_y - 1;
    }

    MPI_Gatherv(
        &values[size_x], local_y * size_x, MPI_FLOAT,
        global, counts, displs, MPI_FLOAT,
        0, MPI_COMM_WORLD
    );

    return global;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    if (argc == 2)
    {
        size_x = atoi(argv[1]);
        size_y = size_x;

        if (size_x < 3)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    mpi_setup();
    stencil_init();

    if (size_x <= 30)
    {
        stencil_t *global = gather_results();

        if (rank == 0)
        {
            printf("# init:\n");
            stencil_display(global, 0, size_x - 1, 0, size_y - 1);
            free(global);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double t1 = MPI_Wtime();

    int s = 0;

    while (s < stencil_max_steps)
    {
        int local_convergence = stencil_step();
        int global_convergence;

        MPI_Allreduce(
            &local_convergence,
            &global_convergence,
            1,
            MPI_INT,
            MPI_LAND,
            MPI_COMM_WORLD
        );

        s++;

        if (global_convergence)
            break;
    }

    double elapsed = MPI_Wtime() - t1;
    double total_time;

    MPI_Reduce(
        &elapsed, &total_time, 1,
        MPI_DOUBLE, MPI_MAX, 0,
        MPI_COMM_WORLD
    );

    if (rank == 0)
    {
        double t_usec = total_time * 1e6;

        printf("# steps = %d\n", s);
        printf("# time = %g usecs.\n", t_usec);
        printf("# gflops = %g\n",
               (6.0 * (size_x - 2) * (size_y - 2) * s)
               / (t_usec * 1000.0));
    }

    if (size_x <= 30)
    {
        stencil_t *global = gather_results();

        if (rank == 0)
        {
            stencil_display(global, 0, size_x - 1, 0, size_y - 1);
            stencil_save(global);
            free(global);
        }
    }

    stencil_free();

    MPI_Finalize();

    return 0;
}