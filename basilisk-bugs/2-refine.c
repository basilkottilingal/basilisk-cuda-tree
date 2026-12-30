/* qcc crashes on s.refine() in a loop, with a tree grid. s.prolongation() compiles */
scalar s[];
int main() { init_grid (4); refine (level < 3); foreach() s[] = 1.;
  foreach_level (2) s.refine (point, s); }
