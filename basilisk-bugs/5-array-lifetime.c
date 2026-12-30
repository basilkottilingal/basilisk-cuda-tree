/* the dimensions of w only exist while register_function() is called */
static double w[3] = {1.,2.,3.};
static void myrefine (Point point, scalar s) { foreach_child() s[] = w[1]; }
scalar s[];
int main() { init_grid (4); s.prolongation = myrefine; foreach() s[] = w[1]; }
