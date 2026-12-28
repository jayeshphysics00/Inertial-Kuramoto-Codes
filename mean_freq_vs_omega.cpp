/*
 * kmi_avg_phase_velocity.cpp
 *
 * Kuramoto model with inertia (KMI), with phase lag and triadic
 * (higher-order) interactions:
 *
 *   m * theta_i'' + D * theta_i' = omega_i
 *       + K1 * r1      * sin(psi1 - theta_i - alpha)
 *       + K2 * r1 * r2 * sin(psi2 - theta_i - alpha)
 *
 * where r_p * exp(i*psi_p) = (1/N) * sum_j exp(i*p*theta_j), p = 1, 2.
 *
 * Natural frequencies omega_i ~ N(0, sigma_omega^2).
 *
 * The program integrates the system with an adaptive Dormand-Prince 5(4)
 * Runge-Kutta scheme and writes the average phase velocity <theta_dot_i>
 * of every oscillator against its natural frequency omega_i, computed over
 * the window [T_trans, T_total] from the unwrapped phases:
 *
 *   <theta_dot_i> = [theta_i(T_total) - theta_i(T_trans)] / (T_total - T_trans)
 *
 * Plotting <theta_dot_i> vs omega_i shows the frequency-locked clusters.
 *
 * Build:
 *   g++ -O3 -march=native -std=c++17 -o kmi_avg_phase_velocity kmi_avg_phase_velocity.cpp
 *
 * Run:
 *   ./kmi_avg_phase_velocity
 *
 * Output (tab-separated, sorted by omega):
 *   avg_phase_velocity_vs_omega_k1_4.txt   columns: omega  <theta_dot>
 *
 * Edit the parameters in the PARAMETERS section (K1, K2, A, N, m, ...) and
 * the output filename in main() before running a different case.
 */

#include <bits/stdc++.h>
using namespace std;

// ============================================================
// PARAMETERS
// ============================================================
const int N = 1000;

const double m  = 4.0;
const double D  = 1.0;

const double K1 = 4.0;              // pairwise coupling
const double K2 = 4.0;              // triadic coupling
const double A  = M_PI / 6.0;       // phase lag alpha

const double T_total = 1500.0;
const double T_trans = 1000.0;

// RK45 parameters
const double dt_initial = 0.01;
const double dt_min     = 1e-7;
const double dt_max     = 0.02;
const double tolerance  = 1e-10;

// Gaussian frequency distribution
const double sigma_omega = 1.0;

static mt19937_64 rng(123456789ULL);


// ============================================================
// GAUSSIAN RANDOM NUMBER
// ============================================================
double gauss(double sigma)
{
    static normal_distribution<double> nd(0.0, 1.0);
    return nd(rng) * sigma;
}


// ============================================================
// WRAP ANGLE
// ============================================================
double wrap(double x)
{
    x = fmod(x + M_PI, 2.0 * M_PI);

    if (x < 0.0)
        x += 2.0 * M_PI;

    return x - M_PI;
}


// ============================================================
// ORDER PARAMETERS
// ============================================================
struct OP
{
    double r1;
    double psi1;
    double r2;
    double psi2;
};


OP order_parameters(const vector<double>& theta)
{
    double c1 = 0.0;
    double s1 = 0.0;

    double c2 = 0.0;
    double s2 = 0.0;

    for (int i = 0; i < N; i++)
    {
        double th = theta[i];

        c1 += cos(th);
        s1 += sin(th);

        c2 += cos(2.0 * th);
        s2 += sin(2.0 * th);
    }

    c1 /= N;
    s1 /= N;

    c2 /= N;
    s2 /= N;

    OP op;

    op.r1 = sqrt(c1*c1 + s1*s1);
    op.psi1 = atan2(s1, c1);

    op.r2 = sqrt(c2*c2 + s2*s2);
    op.psi2 = atan2(s2, c2);

    return op;
}


// ============================================================
// ACCELERATION
//
// m theta_ddot + D theta_dot
//     = omega_i
//       + K1 r1 sin(psi1 - theta_i - A)
//       + K2 r1 r2 sin(psi2 - theta_i - A)
//
// Therefore
//
// theta_ddot = [ ... - D theta_dot ] / m
// ============================================================
void acceleration(
    const vector<double>& theta,
    const vector<double>& velocity,
    const vector<double>& omega,
    vector<double>& acc)
{
    OP op = order_parameters(theta);

    for (int i = 0; i < N; i++)
    {
        double coupling1 =
            K1 * op.r1 *
            sin(op.psi1 - theta[i] - A);

        double coupling2 =
            K2 * op.r1 * op.r2 *
            sin(op.psi2 - theta[i] - A);

        acc[i] =
            (
                omega[i]
                + coupling1
                + coupling2
                - D * velocity[i]
            ) / m;
    }
}


// ============================================================
// RK45 DORMAND-PRINCE
// ============================================================
bool RK45_step(
    vector<double>& theta,
    vector<double>& velocity,
    const vector<double>& omega,
    double& dt)
{
    const int n = N;

    vector<double> k1x(n), k2x(n), k3x(n), k4x(n),
                   k5x(n), k6x(n), k7x(n);

    vector<double> k1v(n), k2v(n), k3v(n), k4v(n),
                   k5v(n), k6v(n), k7v(n);

    vector<double> xt(n), vt(n);
    vector<double> acc(n);

    // --------------------------------------------------------
    // Stage 1
    // --------------------------------------------------------
    acceleration(theta, velocity, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k1x[i] = velocity[i];
        k1v[i] = acc[i];
    }


    // --------------------------------------------------------
    // Stage 2
    // --------------------------------------------------------
    for (int i = 0; i < n; i++)
    {
        xt[i] =
            theta[i] + dt * (1.0/5.0) * k1x[i];

        vt[i] =
            velocity[i] + dt * (1.0/5.0) * k1v[i];
    }

    acceleration(xt, vt, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k2x[i] = vt[i];
        k2v[i] = acc[i];
    }


    // --------------------------------------------------------
    // Stage 3
    // --------------------------------------------------------
    for (int i = 0; i < n; i++)
    {
        xt[i] =
            theta[i]
            + dt * (
                3.0/40.0 * k1x[i]
                + 9.0/40.0 * k2x[i]
            );

        vt[i] =
            velocity[i]
            + dt * (
                3.0/40.0 * k1v[i]
                + 9.0/40.0 * k2v[i]
            );
    }

    acceleration(xt, vt, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k3x[i] = vt[i];
        k3v[i] = acc[i];
    }


    // --------------------------------------------------------
    // Stage 4
    // --------------------------------------------------------
    for (int i = 0; i < n; i++)
    {
        xt[i] =
            theta[i]
            + dt * (
                44.0/45.0 * k1x[i]
                - 56.0/15.0 * k2x[i]
                + 32.0/9.0 * k3x[i]
            );

        vt[i] =
            velocity[i]
            + dt * (
                44.0/45.0 * k1v[i]
                - 56.0/15.0 * k2v[i]
                + 32.0/9.0 * k3v[i]
            );
    }

    acceleration(xt, vt, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k4x[i] = vt[i];
        k4v[i] = acc[i];
    }


    // --------------------------------------------------------
    // Stage 5
    // --------------------------------------------------------
    for (int i = 0; i < n; i++)
    {
        xt[i] =
            theta[i]
            + dt * (
                19372.0/6561.0 * k1x[i]
                - 25360.0/2187.0 * k2x[i]
                + 64448.0/6561.0 * k3x[i]
                - 212.0/729.0 * k4x[i]
            );

        vt[i] =
            velocity[i]
            + dt * (
                19372.0/6561.0 * k1v[i]
                - 25360.0/2187.0 * k2v[i]
                + 64448.0/6561.0 * k3v[i]
                - 212.0/729.0 * k4v[i]
            );
    }

    acceleration(xt, vt, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k5x[i] = vt[i];
        k5v[i] = acc[i];
    }


    // --------------------------------------------------------
    // Stage 6
    // --------------------------------------------------------
    for (int i = 0; i < n; i++)
    {
        xt[i] =
            theta[i]
            + dt * (
                9017.0/3168.0 * k1x[i]
                - 355.0/33.0 * k2x[i]
                + 46732.0/5247.0 * k3x[i]
                + 49.0/176.0 * k4x[i]
                - 5103.0/18656.0 * k5x[i]
            );

        vt[i] =
            velocity[i]
            + dt * (
                9017.0/3168.0 * k1v[i]
                - 355.0/33.0 * k2v[i]
                + 46732.0/5247.0 * k3v[i]
                + 49.0/176.0 * k4v[i]
                - 5103.0/18656.0 * k5v[i]
            );
    }

    acceleration(xt, vt, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k6x[i] = vt[i];
        k6v[i] = acc[i];
    }


    // --------------------------------------------------------
    // 5th-order solution
    // --------------------------------------------------------
    vector<double> theta5(n);
    vector<double> vel5(n);

    for (int i = 0; i < n; i++)
    {
        theta5[i] =
            theta[i]
            + dt * (
                35.0/384.0 * k1x[i]
                + 500.0/1113.0 * k3x[i]
                + 125.0/192.0 * k4x[i]
                - 2187.0/6784.0 * k5x[i]
                + 11.0/84.0 * k6x[i]
            );

        vel5[i] =
            velocity[i]
            + dt * (
                35.0/384.0 * k1v[i]
                + 500.0/1113.0 * k3v[i]
                + 125.0/192.0 * k4v[i]
                - 2187.0/6784.0 * k5v[i]
                + 11.0/84.0 * k6v[i]
            );
    }


    // --------------------------------------------------------
    // Stage 7
    // --------------------------------------------------------
    acceleration(theta5, vel5, omega, acc);

    for (int i = 0; i < n; i++)
    {
        k7x[i] = vel5[i];
        k7v[i] = acc[i];
    }


    // --------------------------------------------------------
    // 4th-order solution
    // --------------------------------------------------------
    double max_error = 0.0;

    for (int i = 0; i < n; i++)
    {
        double theta4 =
            theta[i]
            + dt * (
                5179.0/57600.0 * k1x[i]
                + 7571.0/16695.0 * k3x[i]
                + 393.0/640.0 * k4x[i]
                - 92097.0/339200.0 * k5x[i]
                + 187.0/2100.0 * k6x[i]
                + 1.0/40.0 * k7x[i]
            );

        double vel4 =
            velocity[i]
            + dt * (
                5179.0/57600.0 * k1v[i]
                + 7571.0/16695.0 * k3v[i]
                + 393.0/640.0 * k4v[i]
                - 92097.0/339200.0 * k5v[i]
                + 187.0/2100.0 * k6v[i]
                + 1.0/40.0 * k7v[i]
            );

        double err_theta = fabs(theta5[i] - theta4);
        double err_vel   = fabs(vel5[i] - vel4);

        max_error = max(max_error,
                        max(err_theta, err_vel));
    }


    // --------------------------------------------------------
    // Adaptive timestep
    // --------------------------------------------------------
    if (max_error <= tolerance)
    {
        theta.swap(theta5);
        velocity.swap(vel5);

        double safety = 0.9;

        double factor;

        if (max_error == 0.0)
            factor = 5.0;
        else
            factor =
                safety * pow(tolerance / max_error, 0.2);

        factor = min(5.0, max(0.2, factor));

        dt *= factor;

        dt = min(dt, dt_max);
        dt = max(dt, dt_min);

        return true;
    }
    else
    {
        double safety = 0.9;

        double factor =
            safety * pow(tolerance / max_error, 0.2);

        factor = max(0.1, min(0.5, factor));

        dt *= factor;

        dt = max(dt, dt_min);

        return false;
    }
}


// ============================================================
// MAIN
// ============================================================
int main()
{
    cout << "Starting simulation...\n";

    // --------------------------------------------------------
    // Allocate
    // --------------------------------------------------------
    vector<double> omega(N);
    vector<double> theta(N);
    vector<double> velocity(N);

    // --------------------------------------------------------
    // Generate Gaussian frequencies
    // --------------------------------------------------------
    for (int i = 0; i < N; i++)
    {
        omega[i] = gauss(sigma_omega);

        theta[i] = uniform_real_distribution<double>(
            -M_PI, M_PI)(rng);

        velocity[i] = omega[i];
    }


    // --------------------------------------------------------
    // Store initial theta
    // --------------------------------------------------------
    vector<double> theta_trans(N);

    // --------------------------------------------------------
    // Integration
    // --------------------------------------------------------
    double t = 0.0;
    double dt = dt_initial;

    long long accepted = 0;
    long long rejected = 0;

    while (t < T_total)
    {
        if (t + dt > T_total)
            dt = T_total - t;

        bool accepted_step =
            RK45_step(theta, velocity, omega, dt);

        if (accepted_step)
        {
            t += dt;
            accepted++;

            // Save theta at beginning of averaging window
            if (t >= T_trans && theta_trans[0] == 0.0)
            {
                theta_trans = theta;
            }
        }
        else
        {
            rejected++;
        }

        if (accepted % 10000 == 0)
        {
            cout << "\r"
                 << "t = " << t
                 << " / " << T_total
                 << "   dt = " << dt
                 << flush;
        }
    }

    cout << "\nSimulation finished.\n";


    // ========================================================
    // IMPORTANT:
    //
    // Because theta is allowed to rotate continuously, DO NOT
    // use wrapped theta for calculating average phase velocity.
    //
    // <theta_dot> = [theta(T)-theta(T_trans)]
    //               / (T-T_trans)
    // ========================================================

    double averaging_time =
        T_total - T_trans;

    vector<double> avg_velocity(N);

    for (int i = 0; i < N; i++)
    {
        avg_velocity[i] =
            (theta[i] - theta_trans[i])
            / averaging_time;
    }


    // ========================================================
    // SORT BY OMEGA
    // ========================================================
    vector<int> index(N);

    iota(index.begin(), index.end(), 0);

    sort(index.begin(), index.end(),
         [&](int a, int b)
         {
             return omega[a] < omega[b];
         });


    // ========================================================
    // SAVE DATA
    // ========================================================
    string filename =
        "avg_phase_velocity_vs_omega_k1_4.txt";

    ofstream fout(filename);

    fout << "# omega\t<theta_dot>\n";

    for (int j = 0; j < N; j++)
    {
        int i = index[j];

        fout << setprecision(12)
             << omega[i] << "\t"
             << avg_velocity[i] << "\n";
    }

    fout.close();


    cout << "\nData saved to:\n"
         << filename << "\n";

    cout << "Accepted RK45 steps = "
         << accepted << "\n";

    cout << "Rejected RK45 steps = "
         << rejected << "\n";

    return 0;
}
