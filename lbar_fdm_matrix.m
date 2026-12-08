% Steady 2D Heat Conduction in an L-Bar (FDM Matrix Approach - Gauss-Seidel)
clear; clc;

A = [ 2.064 -1      0     -1      0      0      0      0      0;
     -1      4.128 -1      0     -2      0      0      0      0;
      0     -1      2.128  0      0     -1      0      0      0;
     -1      0      0      4     -2      0      0      0      0;
      0     -1      0     -1      4     -1      0      0      0;
      0      0     -1      0     -2      6.128 -1      0      0;
      0      0      0      0      0     -1      4.128 -1      0;
      0      0      0      0      0      0     -1      4.128 -1;
      0      0      0      0      0      0      0     -1      2.064];

b = [11.2; 22.4; 12.8; 109.2; 109.2; 212; 202.4; 202.4; 105.2];

D = diag(diag(A));
L = tril(A, -1);
U = triu(A, 1);

T = zeros(9, 1);
for k = 1:100
    T_new = inv(D + L) * (b - U * T);
    if max(abs(T_new - T)) < 1e-6, break; end
    T = T_new;
end

disp('Nodal Temperatures T1..T9 (C):')
disp(T_new)
