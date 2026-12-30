/* the dimensions of w are written as {23,0} instead of {2,3,0} */
static double w[2][3] = {{1.,2.,3.},{4.,5.,6.}};
scalar s[];
int main() { init_grid (4); foreach() s[] = w[1][0]; }
