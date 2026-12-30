/* Fields made with automatic() are not freed when the same function also has a normal
   local field, or a second automatic() one. Prints the number of fields in memory */

#define FIELDS (int) (datasize/sizeof(real))

void one (scalar s = {-1})
{
  scalar a = automatic (s);
  foreach()
    a[] = 0.;
}

void both (scalar s = {-1})
{
  scalar a = automatic (s);
  scalar b[];
  foreach()
    a[] = b[] = 0.;
}

void two (scalar s = {-1}, scalar t = {-1})
{
  scalar a = automatic (s), b = automatic (t);
  foreach()
    a[] = b[] = 0.;
}

int main()
{
  init_grid (8);
  fprintf (stderr, "one automatic():             ");
  for (int i = 0; i < 5; i++)
    one(), fprintf (stderr, " %d", FIELDS);
  fprintf (stderr, "\nautomatic() and scalar b[]:  ");
  for (int i = 0; i < 5; i++)
    both(), fprintf (stderr, " %d", FIELDS);
  fprintf (stderr, "\ntwo automatic():             ");
  for (int i = 0; i < 5; i++)
    two(), fprintf (stderr, " %d", FIELDS);
  fprintf (stderr, "\n");
}
