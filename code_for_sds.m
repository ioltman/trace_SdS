
% Simplified small-time approximation of the diagonal kernel U(t,x,x)
% for the cosine propagator of the 1-D wave equation:
%   u_tt = u_xx - V(x) u
% with V(x) = (ell^2 + 1/4) * sech^2(x).
%
% Method: For each grid point x_j, launch a normalized Gaussian "delta"
% centered at x_j with zero initial velocity (cosine propagator), evolve
% for small time using leapfrog, and read u(x_j,t_n) for both the true V
% and the free case V=0. Store U(t_n,x_j,x_j) = u_scatt - u_free for all x_j.
% Then animate U(t,x,x) over time with fixed y-limits.
%
% Assumptions: L is large, t_final is small -> boundary effects negligible.
% No boundary masks, no sponge layers, no caching.

clear; close all; clc;

%% -------------------- Parameters --------------------
% Potential: V(x) = (ell^2 + 1/4) * sech^2(x)
ell = 1;

% Spatial domain and discretization
L   = 50;                 % half-length: domain is [-L, L]
N   = 1001;               % number of grid points (odd preferred so x=0 is on grid)
x   = linspace(-L, L, N)'; 
dx  = x(2) - x(1);

% Time window (small-time regime)
t_final = 20;            % total time to run (keep small)
CFL     = 0.9;
dt      = CFL * dx;       % leapfrog CFL: dt <= dx for c=1
Nt      = max(1, floor(t_final / dt));
tgrid   = (1:Nt) * dt;

% Approximate delta width (Gaussian)
delta_sigma = 0.15;       % narrower -> sharper delta (increase N if you reduce this)

%% -------------------- Potential --------------------
V = (ell^2 + 1/4) * sech(x).^2;

%% -------------------- Storage for U(t, x, x) --------------------
% Udiag_mat: rows = time steps (n=1..Nt), cols = spatial points (j=1..N)
Udiag_mat = zeros(Nt, N);  % initialize ALL entries to zero

%% -------------------- Precompute (for local windows) --------------------
% Local window radius: R ~ t_final plus padding to contain the Gaussian bump
window_pad_sigma_mult = 4.0;     % include ~4 sigma on each side
window_pad_extra      = 0.5;     % small numeric padding
R_base = t_final + window_pad_extra + window_pad_sigma_mult * delta_sigma;

%% -------------------- Main loop over spatial points --------------------
fprintf('Computing corrected U(t,x,x) = u_scatt - u_free for all x (N=%d), Nt=%d...\n', N, Nt);

for j = 1:N
    xj = x(j);

    % Define local window [xj - R, xj + R] and clip to domain
    R   = R_base;
    jL  = max(1, floor((xj - R - x(1))/dx) + 1);
    jR  = min(N, ceil((xj + R - x(1))/dx) + 1);

    x_loc = x(jL:jR);
    V_loc = V(jL:jR);
    M     = numel(x_loc);
    dxloc = dx;

    % Discrete Laplacian on local window (2nd order centered)
    e    = ones(M,1);
    Dxx  = spdiags([e -2*e e], -1:1, M, M) / dxloc^2;

    % Initial data: normalized Gaussian centered at xj (cosine propagator -> v0 = 0)
    u_scatt = exp(-(x_loc - xj).^2/(2*delta_sigma^2));
    u_scatt = u_scatt / (sum(u_scatt) * dxloc);  % discrete normalization
    u_free  = u_scatt;                            % same initial data for free run

    % Staggered velocities at half-step
    vH_scatt = zeros(M,1);
    vH_free  = zeros(M,1);

    % Initialize leapfrog for both runs
    vH_scatt = vH_scatt + 0.5*dt * (Dxx*u_scatt - V_loc.*u_scatt);
    vH_free  = vH_free  + 0.5*dt * (Dxx*u_free);  % V = 0

    % Index nearest to xj inside the local window
    [~, jloc_center] = min(abs(x_loc - xj));

    % Time stepping: scattering minus free baseline
    for n = 1:Nt
        % Displacement updates
        u_scatt = u_scatt + dt * vH_scatt;
        u_free  = u_free  + dt * vH_free;

        % Minimal end clamps (harmless for small t with large L)
        u_scatt(1) = 0; u_scatt(end) = 0;
        u_free(1)  = 0; u_free(end)  = 0;

        % Velocity half-step updates
        vH_scatt = vH_scatt + dt * (Dxx*u_scatt - V_loc.*u_scatt);
        vH_free  = vH_free  + dt * (Dxx*u_free);  % V = 0

        % Store diagonal value: scattering minus free
        Udiag_mat(n, j) = u_scatt(jloc_center) - u_free(jloc_center);
    end
end

fprintf('Done. Building animation...\n');



%% -------------------- Print last U(t,x,x) and trace over time --------------------
n_last = Nt;
U_last = Udiag_mat(n_last, :).';   % column vector
fprintf('\n--- Last corrected U(t, x, x) at t = %.6f ---\n', tgrid(n_last));
fprintf('Vector length: %d (covers all x grid points)\n', numel(U_last));
fprintf('Sample entries:\n');
fprintf('  U_last(1)    = %.6e at x = %.3f\n', U_last(1),      x(1));
fprintf('  U_last(mid)  = %.6e at x = %.3f\n', U_last(ceil(N/2)), x(ceil(N/2)));
fprintf('  U_last(end)  = %.6e at x = %.3f\n', U_last(end),    x(end));

trace_t = sum(Udiag_mat, 2) * dx;  % Nt x 1, flat trace over time
fprintf('\n--- Trace over time (free-subtracted) ---\n');
fprintf('Computed at Nt = %d time steps, dt = %.6f\n', Nt, dt);
fprintf('  tr_flat U(t=%.6f) = %.6e\n', tgrid(1), trace_t(1));
fprintf('  tr_flat U(t=%.6f) = %.6e\n', tgrid(n_last), trace_t(n_last));


%% -------------------- Plot: flat trace over time with analytic dotted line ---
PLOT_trace_curve = true;
if PLOT_trace_curve
   
%% -------------------- Plot: Trace formula vs Numerical Approximation (paper-ready) ---
% Use LaTeX everywhere

%% -------------------- Plot: Trace formula vs Numerical Approximation (paper-ready; LaTeX) ---
% Use LaTeX everywhere
set(groot, 'defaultTextInterpreter','latex');
set(groot, 'defaultAxesTickLabelInterpreter','latex');
set(groot, 'defaultLegendInterpreter','latex');

% (Optional) set a reasonable figure size for papers
figure('Color','w', 'Position', [100 100 800 500]);  % ~8 in × 5 in

% ---- STYLE SETTINGS (paper-friendly) ----
fs_tick   = 20;  % axis tick labels
fs_label  = 25;  % x/y labels
fs_title  = 25;  % title
fs_legend = 20;  % legend font size

lw_num    = 2.0; % numerical line width
lw_ana    = 2.5; % analytic line width
ms_num    = 7;   % numerical marker size

% Numerical trace: black dots (connected)
plot(tgrid, trace_t, 'k-o', 'LineWidth', lw_num, 'MarkerSize', ms_num, ...
     'DisplayName', 'Numerical'); 
hold on; grid on; grid minor;

% Analytic comparison curve:
% A(t) = 1/2 * ( (cos(ell*t) - exp(-t/2)) / sinh(t/2) - 1 )
t  = tgrid(:);
At = 0.5 * ( (cos(ell*t) - exp(-t/2)) ./ sinh(t/2) - 1 );

% Safe handling at t=0 (sinh(0)=0): use the limiting value
tol0 = 1e-12;
At(t < tol0) = - (ell^2 + 1) / 2;

% Plot analytic curve as solid red line
plot(tgrid, At, 'r-', 'LineWidth', lw_ana, 'DisplayName', 'Analytic');

% Axes labels and title (LaTeX)
xlabel('$t$', 'FontSize', fs_label);
ylabel('$\mathrm{Tr}\!\big(U_{V_{\mathrm{PT}}}(t)\;-\;U_{0}(t)\big)$', 'FontSize', fs_label);

% *** Title updated per your request ***
title('Trace formula compared to numerical approximation for P\"oschl-Teller potential', ...
      'FontSize', fs_title);

% Legend
leg = legend('Location','best');
set(leg, 'FontSize', fs_legend);
axis([0 12 -1 0]);
% Axes tick font sizes
set(gca, 'FontSize', fs_tick);



hold off;



end
