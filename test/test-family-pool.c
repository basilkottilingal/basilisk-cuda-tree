/**
# Random use of the pool of families

Each cell and each family in use holds a value which nobody else has, so that
a family given twice, or a value lost when the arrays grow, is seen. */

#include <stdio.h>
#include <stdlib.h>
#include "family-pool.h"

#define N 60000              // families followed by the test
#define NC (1 << dimension)
enum { NEVER, INUSE, FREED, REUSABLE };

static long checks = 0, failures = 0, changes = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 5)       \
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

static int state[N], list[N], n = 0;  // list: the families in use
static double stamp[N], now = 0;
static char before[N];       // in use at the last family_commit()
static int out[N];

static double * a = NULL;                     // for each cell
static unsigned char * flags = NULL;          // for each cell
static struct { double v; int f; } * b = NULL; // for each family
static double * late = NULL;                  // attached during the test

static int lowest = 0;       // no reusable family before this one

static void commit (FamilyPool * p)
{
  // the changes, against what this test knows
  int na = family_added (p, NULL), nr = family_removed (p, NULL), i = 0;
  CHECK (family_added (p, out) == na);
  for (int f = 0; f < N; f++)
    if (state[f] == INUSE && !before[f])
      { CHECK (i < na && out[i] == f); i++; }
  CHECK (i == na);
  CHECK (family_removed (p, out) == nr);
  i = 0;
  for (int f = 0; f < N; f++)
    if (state[f] != INUSE && before[f])
      { CHECK (i < nr && out[i] == f); i++; }
  CHECK (i == nr);
  changes += na + nr;

  family_commit (p);
  CHECK (family_added (p, out) == 0 && family_removed (p, out) == 0);
  for (int f = 0; f < N; f++) {
    if (state[f] == FREED)
      state[f] = REUSABLE;
    before[f] = state[f] == INUSE;
  }
  lowest = 0;
}

static int take (FamilyPool * p)
{
  int f = family_alloc (p), first = family_first (p, f);
  CHECK (f >= 0 && f < N && f < family_end (p));
  CHECK (state[f] == NEVER || state[f] == REUSABLE);
  // the lowest one
  while (lowest < N && state[lowest] != REUSABLE)
    lowest++;
  CHECK (lowest < N ? f == lowest : f == family_end (p) - 1);
  state[f] = INUSE, stamp[f] = ++now, list[n++] = f;
  for (int c = 0; c < NC; c++)
    a[first + c] = NC*now + c, flags[first + c] = (f + c) % 251;
  b[f].v = now, b[f].f = f;
  if (late)
    for (int c = 0; c < NC; c++)
      late[first + c] = - now;
  return f;
}

static void verify (FamilyPool * p, int nroot, int check_late)
{
  for (int i = 0; i < nroot; i++)
    CHECK (a[i] == - i && flags[i] == i % 251);
  for (int i = 0; i < n; i++) {
    int f = list[i], first = family_first (p, f);
    CHECK (family_is_used (p, f) && b[f].f == f && b[f].v == stamp[f]);
    for (int c = 0; c < NC; c++) {
      CHECK (a[first + c] == NC*stamp[f] + c);
      CHECK (flags[first + c] == (f + c) % 251);
      CHECK (!check_late || late[first + c] == - stamp[f]);
    }
  }
  CHECK (family_used (p) == n && family_end (p) <= family_max (p));
}

int main()
{
  int nroot = 1;
  for (int d = 0; d < dimension; d++)
    nroot *= 5;
  FamilyPool * p = family_pool_new (nroot, 1); // small, to grow often
  family_attach_cells (p, a);
  family_attach_cells (p, flags);
  family_attach (p, b);
  for (int i = 0; i < nroot; i++)
    a[i] = - i, flags[i] = i % 251;
  CHECK (family_ids (p) == nroot);

  srand (1);
  int growths = 0, reused = 0;
  for (int round = 0; round < 40; round++) {
    if (round == 20) {
      family_attach_cells (p, late);
      for (int i = 0; i < n; i++)
        for (int c = 0; c < NC; c++)
          late[family_first (p, list[i]) + c] = - stamp[list[i]];
    }
    // more allocations than frees at first, then the contrary, then both
    int more = round < 15 ? 70 : round < 25 ? 30 : 50;
    for (int i = 0; i < 3000; i++)
      if (n == 0 || rand() % 100 < more) {
        int max = family_max (p), end = family_end (p);
        take (p);
        growths += family_max (p) != max, reused += family_end (p) == end;
      }
      else {
        int j = rand() % n, f = list[j];
        family_free (p, f);
        CHECK (!family_is_used (p, f));
        state[f] = FREED, list[j] = list[--n];
        // the old values stay until family_commit()
        CHECK (b[f].v == stamp[f] && a[family_first (p, f)] == NC*stamp[f]);
      }
    if (round % 3 == 0)
      commit (p);
    verify (p, nroot, late != NULL);
  }

  // all the reusable ones are given before any new one
  commit (p);
  int end = family_end (p);
  while (family_used (p) < end)
    take (p);
  CHECK (family_end (p) == end && family_ids (p) == nroot + end*NC);

  int max = family_max (p);
  family_reserve (p, max/2);
  CHECK (family_max (p) == max);
  family_reserve (p, max + 7);
  CHECK (family_max (p) == max + 7);
  verify (p, nroot, 1);

  family_detach (p, a);
  CHECK (a == NULL && b != NULL && flags != NULL && late != NULL);
  family_reserve (p, 2*max);
  for (int i = 0; i < n; i++)
    CHECK (b[list[i]].v == stamp[list[i]] &&
           late[family_first (p, list[i])] == - stamp[list[i]]);
  family_pool_destroy (p);
  CHECK (b == NULL && flags == NULL && late == NULL);

  CHECK (growths > 10 && reused > 1000 && changes > 10000);
  printf ("%dD: %d families, arrays doubled %d times, %d reused\n",
          dimension, end, growths, reused);
  printf ("%dD: %ld checks, %ld failures\n", dimension, checks, failures);
  return failures > 0;
}
