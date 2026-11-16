% Regenerates matlab_v5_rand_state0_draws.txt in MATLAB (legacy generator selected by 'state').
% Not run by the author of this repository (no MATLAB here): the file in this repository was
% exported from MATLAB R2026b with the same two calls.
rand('state', 0);
x = rand(5006, 1);
fid = fopen('matlab_v5_rand_state0_draws.txt', 'w');
fprintf(fid, '%.17g\n', x);
fclose(fid);
