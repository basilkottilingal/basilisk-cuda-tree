#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
#include "family-pool.h"

/**
Sets of families are arrays of bits: family f is bit f % 64 of word f/64. So
the search for a free family skips 64 of them at a time, and it goes through
the words only once between two calls to family_commit(), as no family becomes
free in the meantime. */

#define WORD(f)   ((f) >> 6)
#define BIT(f)    ((uint64_t) 1 << ((f) & 63))
#define WORDS(n)  (((size_t) (n) + 63)/64)

typedef struct {
  void * address;       /* of the variable which holds the array */
  size_t size;          /* of one value */
  int cells;            /* one value for each cell, or for each family */
} Attached;

struct _FamilyPool {
  int nroot;
  int end, max;         /* families given at least once, allocated */
  int used, nfree;
  uint64_t * free;      /* can be given */
  uint64_t * pending;   /* freed since the last commit: cannot be given yet */
  uint64_t * added;     /* given since the last commit */
  size_t word;          /* there is no free family in the words before */
  Attached * arrays;
  int narrays, maxarrays;
};

static void fail (const char * what)
{
  fprintf (stderr, "family-pool: %s\n", what);
  abort ();
}

static void * grow (void * a, size_t n, size_t size)
{
  if (size && n > (size_t) -1/size)
    fail ("out of memory");
  n *= size;
  a = realloc (a, n > 0 ? n : 1);
  if (!a)
    fail ("out of memory");
  return a;
}

static uint64_t * grow_bits (uint64_t * a, size_t old, size_t n)
{
  a = (uint64_t *) grow (a, n, sizeof (uint64_t));
  memset (a + old, 0, (n - old)*sizeof (uint64_t));
  return a;
}

/* The type of the pointer is not known here: copy it as bytes */
static void * get (const Attached * a)
{
  void * v;
  memcpy (&v, a->address, sizeof (void *));
  return v;
}

static void set (const Attached * a, void * v)
{
  memcpy (a->address, &v, sizeof (void *));
}

static size_t length (const FamilyPool * p, const Attached * a)
{
  return a->cells ? p->nroot + ((size_t) p->max << dimension) : (size_t) p->max;
}

/* ids are int */
static int limit (const FamilyPool * p)
{
  return (INT_MAX - p->nroot) >> dimension;
}

void family_reserve (FamilyPool * p, int max)
{
  if (max <= p->max)
    return;
  if (max > limit (p))
    fail ("too many cells for an int id");
  size_t old = WORDS (p->max), n = WORDS (max);
  p->free = grow_bits (p->free, old, n);
  p->pending = grow_bits (p->pending, old, n);
  p->added = grow_bits (p->added, old, n);
  p->max = max;
  for (int i = 0; i < p->narrays; i++) {
    Attached * a = p->arrays + i;
    set (a, grow (get (a), length (p, a), a->size));
  }
}

FamilyPool * family_pool_new (int nroot, int max)
{
  if (nroot < 0 || max < 0)
    fail ("negative size");
  FamilyPool * p = (FamilyPool *) calloc (1, sizeof (FamilyPool));
  if (!p)
    fail ("out of memory");
  p->nroot = nroot;
  family_reserve (p, max ? max : FAMILY_POOL_MIN);
  return p;
}

void family_pool_destroy (FamilyPool * p)
{
  if (!p)
    return;
  while (p->narrays)
    family_detach_array (p, p->arrays [p->narrays - 1].address);
  free (p->arrays);
  free (p->free);
  free (p->pending);
  free (p->added);
  free (p);
}

int family_alloc (FamilyPool * p)
{
  int f;
  if (p->nfree > 0) {
    while (!p->free [p->word])
      p->word++;
    f = 64*p->word + __builtin_ctzll (p->free [p->word]);
    p->free [p->word] &= ~BIT (f);
    p->nfree--;
  }
  else {
    if (p->end == p->max) {
      if (p->max == limit (p))
        fail ("too many cells for an int id");
      family_reserve (p, p->max > limit (p)/2 ? limit (p) : 2*p->max);
    }
    f = p->end++;
  }
  p->added [WORD (f)] |= BIT (f);
  p->used++;
  return f;
}

void family_free (FamilyPool * p, int family)
{
  if (!family_is_used (p, family))
    fail ("freeing a family which is not in use");
  p->pending [WORD (family)] |= BIT (family);
  p->used--;
}

void family_commit (FamilyPool * p)
{
  for (size_t w = 0; w < WORDS (p->end); w++) {
    p->free [w] |= p->pending [w];
    p->pending [w] = p->added [w] = 0;
  }
  p->nfree = p->end - p->used;
  p->word = 0;
}

void family_renumber (FamilyPool * p, const int * order)
{
  if (family_added (p, NULL) || family_removed (p, NULL))
    fail ("renumbering before family_commit()");
  /* each family once: a value would be lost otherwise */
  for (int f = 0; f < p->used; f++) {
    int g = order [f];
    if (!family_is_used (p, g) || p->added [WORD (g)] & BIT (g))
      fail ("this is not an order of the families in use");
    p->added [WORD (g)] |= BIT (g);
  }
  OMP_LOOP
  for (int i = 0; i < p->narrays; i++) {
    Attached * a = p->arrays + i;
    size_t head = a->cells ? p->nroot*a->size : 0;
    size_t size = a->cells ? a->size << dimension : a->size;
    char * old = (char *) get (a);
    char * new = (char *) grow (NULL, length (p, a), a->size);
    memcpy (new, old, head);
    /* a constant size is much faster to copy */
#define MOVE(n) for (int f = 0; f < p->used; f++)                       \
      memcpy (new + head + f*(size_t) (n), old + head + order [f]*(size_t) (n), n)
    switch (size) {
    case 1:  MOVE (1);  break;
    case 4:  MOVE (4);  break;
    case 8:  MOVE (8);  break;
    case 32: MOVE (32); break;
    case 64: MOVE (64); break;
    default: MOVE (size);
    }
#undef MOVE
    free (old);
    set (a, new);
  }
  p->end = p->used;
  p->nfree = 0, p->word = 0;
  size_t bytes = WORDS (p->max)*sizeof (uint64_t);
  memset (p->free, 0, bytes);
  memset (p->added, 0, bytes);
}

/* The families of set a which are not in b */
static int difference (const FamilyPool * p, const uint64_t * a,
                       const uint64_t * b, int * list)
{
  int n = 0;
  for (size_t w = 0; w < WORDS (p->end); w++) {
    uint64_t bits = a [w] & ~b [w];
    if (!list)
      n += __builtin_popcountll (bits);
    else
      for (; bits; bits &= bits - 1)     /* removes the lowest bit */
        list [n++] = 64*w + __builtin_ctzll (bits);
  }
  return n;
}

int family_added (const FamilyPool * p, int * list)
{
  return difference (p, p->added, p->pending, list);
}

int family_removed (const FamilyPool * p, int * list)
{
  return difference (p, p->pending, p->added, list);
}

void family_attach_array (FamilyPool * p, void * address, size_t size,
                          int cells)
{
  Attached a = { address, size, cells };
  if (get (&a))
    fail ("the array to attach is not NULL");
  if (p->narrays == p->maxarrays) {
    p->maxarrays = p->maxarrays ? 2*p->maxarrays : 64;
    p->arrays = (Attached *) grow (p->arrays, p->maxarrays, sizeof (Attached));
  }
  set (&a, grow (NULL, length (p, &a), size));
  p->arrays [p->narrays++] = a;
}

void family_detach_array (FamilyPool * p, void * address)
{
  for (int i = 0; i < p->narrays; i++)
    if (p->arrays [i].address == address) {
      free (get (p->arrays + i));
      set (p->arrays + i, NULL);
      p->arrays [i] = p->arrays [--p->narrays];
      return;
    }
  fail ("detaching an array which is not attached");
}

int family_first (const FamilyPool * p, int family)
{
  return p->nroot + (family << dimension);
}

int family_used (const FamilyPool * p)
{
  return p->used;
}

int family_end (const FamilyPool * p)
{
  return p->end;
}

int family_max (const FamilyPool * p)
{
  return p->max;
}

int family_ids (const FamilyPool * p)
{
  return family_first (p, p->end);
}

int family_is_used (const FamilyPool * p, int family)
{
  return family >= 0 && family < p->end &&
    !((p->free [WORD (family)] | p->pending [WORD (family)]) & BIT (family));
}
