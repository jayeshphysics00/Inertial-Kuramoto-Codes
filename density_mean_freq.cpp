#include <bits/stdc++.h>
using namespace std;

// ============================================================
// RANDOM NUMBER GENERATOR
// ============================================================
static std::mt19937_64 rng(123456789ULL);

// Gaussian
double gauss(double sigma)
{
    static normal_distribution<double> nd(0.0, 1.0);
    return nd(rng) * sigma;
}

// ============================================================
// ORDER PARAMETERS
// ============================================================
struct OP {
    double r1, psi1;
    double r2, psi2;
};

inline OP order_params(const vector<double>& theta)
{
    const int N = (int)theta.size();

    double c1 = 0.0, s1 = 0.0;
    double c2 = 0.0, s2 = 0.0;

    for(int i = 0; i < N; i++)
    {
        double th = theta[i];

        double c = cos(th);
        double s = sin(th);

        c1 += c;
        s1 += s;

        // cos(2theta), sin(2theta)
        c2 += 2.0*c*c - 1.0;
        s2 += 2.0*s*c;
    }

    c1 /= N;
    s1 /= N;
    c2 /= N;
    s2 /= N;

    return {
        hypot(c1, s1),
        atan2(s1, c1),
        hypot(c2, s2),
        atan2(s2, c2)
    };
}

// ============================================================
// RHS
//
// dtheta/dt = v
//
// dv/dt = [ -v + omega
//           + K1*r1*sin(psi1-theta-A)
//           + K2*r1*r2*sin(psi2-psi1-theta-A) ] / m
// ============================================================
void rhs(
    int N,
    double m,
    double K1,
    double K2,
    double A,
    const vector<double>& omega,
    const vector<double>& theta,
    const vector<double>& v,
    vector<double>& dtheta,
    vector<double>& dv)
{
    OP op = order_params(theta);

    const double r1   = op.r1;
    const double psi1 = op.psi1;
    const double r2   = op.r2;
    const double psi2 = op.psi2;

    for(int i = 0; i < N; i++)
    {
        dtheta[i] = v[i];

        dv[i] =
            (
                -v[i]
                + omega[i]
                + K1 * r1 *
                  sin(psi1 - theta[i] - A)
                + K2 * r1 * r2 *
                  sin(psi2 - psi1 - theta[i] - A)
            ) / m;
    }
}

// ============================================================
// RK45 DORMAND-PRINCE 5(4)
//
// Returns normalized error estimate.
//
// 7 RHS evaluations per step.
// ============================================================
double rk45_step(
    int N,
    double& dt,
    double m,
    double K1,
    double K2,
    double A,
    const vector<double>& omega,
    vector<double>& theta,
    vector<double>& v,
    double atol,
    double rtol)
{
    // --------------------------------------------------------
    // Static work arrays
    // --------------------------------------------------------
    static vector<double> k1t, k2t, k3t, k4t, k5t, k6t, k7t;
    static vector<double> k1v, k2v, k3v, k4v, k5v, k6v, k7v;

    static vector<double> yt, yv;
    static vector<double> theta5, v5;

    if((int)k1t.size() != N)
    {
        k1t.resize(N);
        k2t.resize(N);
        k3t.resize(N);
        k4t.resize(N);
        k5t.resize(N);
        k6t.resize(N);
        k7t.resize(N);

        k1v.resize(N);
        k2v.resize(N);
        k3v.resize(N);
        k4v.resize(N);
        k5v.resize(N);
        k6v.resize(N);
        k7v.resize(N);

        yt.resize(N);
        yv.resize(N);

        theta5.resize(N);
        v5.resize(N);
    }

    while(true)
    {
        // ====================================================
        // Dormand-Prince coefficients
        // ====================================================

        // ----------------------------------------------------
        // k1
        // ----------------------------------------------------
        rhs(
            N, m, K1, K2, A,
            omega,
            theta, v,
            k1t, k1v
        );

        // ----------------------------------------------------
        // k2
        // y + dt*(1/5) k1
        // ----------------------------------------------------
        for(int i = 0; i < N; i++)
        {
            yt[i] = theta[i] + dt*(1.0/5.0)*k1t[i];
            yv[i] = v[i]     + dt*(1.0/5.0)*k1v[i];
        }

        rhs(
            N, m, K1, K2, A,
            omega,
            yt, yv,
            k2t, k2v
        );

        // ----------------------------------------------------
        // k3
        // ----------------------------------------------------
        for(int i = 0; i < N; i++)
        {
            yt[i] =
                theta[i]
                + dt * (
                    3.0/40.0*k1t[i]
                    + 9.0/40.0*k2t[i]
                );

            yv[i] =
                v[i]
                + dt * (
                    3.0/40.0*k1v[i]
                    + 9.0/40.0*k2v[i]
                );
        }

        rhs(
            N, m, K1, K2, A,
            omega,
            yt, yv,
            k3t, k3v
        );

        // ----------------------------------------------------
        // k4
        // ----------------------------------------------------
        for(int i = 0; i < N; i++)
        {
            yt[i] =
                theta[i]
                + dt * (
                    44.0/45.0*k1t[i]
                    - 56.0/15.0*k2t[i]
                    + 32.0/9.0*k3t[i]
                );

            yv[i] =
                v[i]
                + dt * (
                    44.0/45.0*k1v[i]
                    - 56.0/15.0*k2v[i]
                    + 32.0/9.0*k3v[i]
                );
        }

        rhs(
            N, m, K1, K2, A,
            omega,
            yt, yv,
            k4t, k4v
        );

        // ----------------------------------------------------
        // k5
        // ----------------------------------------------------
        for(int i = 0; i < N; i++)
        {
            yt[i] =
                theta[i]
                + dt * (
                    19372.0/6561.0*k1t[i]
                    - 25360.0/2187.0*k2t[i]
                    + 64448.0/6561.0*k3t[i]
                    - 212.0/729.0*k4t[i]
                );

            yv[i] =
                v[i]
                + dt * (
                    19372.0/6561.0*k1v[i]
                    - 25360.0/2187.0*k2v[i]
                    + 64448.0/6561.0*k3v[i]
                    - 212.0/729.0*k4v[i]
                );
        }

        rhs(
            N, m, K1, K2, A,
            omega,
            yt, yv,
            k5t, k5v
        );

        // ----------------------------------------------------
        // k6
        // ----------------------------------------------------
        for(int i = 0; i < N; i++)
        {
            yt[i] =
                theta[i]
                + dt * (
                    9017.0/3168.0*k1t[i]
                    - 355.0/33.0*k2t[i]
                    + 46732.0/5247.0*k3t[i]
                    + 49.0/176.0*k4t[i]
                    - 5103.0/18656.0*k5t[i]
                );

            yv[i] =
                v[i]
                + dt * (
                    9017.0/3168.0*k1v[i]
                    - 355.0/33.0*k2v[i]
                    + 46732.0/5247.0*k3v[i]
                    + 49.0/176.0*k4v[i]
                    - 5103.0/18656.0*k5v[i]
                );
        }

        rhs(
            N, m, K1, K2, A,
            omega,
            yt, yv,
            k6t, k6v
        );

        // ----------------------------------------------------
        // k7
        // ----------------------------------------------------
        for(int i = 0; i < N; i++)
        {
            theta5[i] =
                theta[i]
                + dt * (
                    35.0/384.0*k1t[i]
                    + 500.0/1113.0*k3t[i]
                    + 125.0/192.0*k4t[i]
                    - 2187.0/6784.0*k5t[i]
                    + 11.0/84.0*k6t[i]
                );

            v5[i] =
                v[i]
                + dt * (
                    35.0/384.0*k1v[i]
                    + 500.0/1113.0*k3v[i]
                    + 125.0/192.0*k4v[i]
                    - 2187.0/6784.0*k5v[i]
                    + 11.0/84.0*k6v[i]
                );
        }

        rhs(
            N, m, K1, K2, A,
            omega,
            theta5, v5,
            k7t, k7v
        );

        // ====================================================
        // 4th-order solution
        // ====================================================
        double err = 0.0;

        for(int i = 0; i < N; i++)
        {
            double theta4 =
                theta[i]
                + dt * (
                    5179.0/57600.0*k1t[i]
                    + 7571.0/16695.0*k3t[i]
                    + 393.0/640.0*k4t[i]
                    - 92097.0/339200.0*k5t[i]
                    + 187.0/2100.0*k6t[i]
                    + 1.0/40.0*k7t[i]
                );

            double v4 =
                v[i]
                + dt * (
                    5179.0/57600.0*k1v[i]
                    + 7571.0/16695.0*k3v[i]
                    + 393.0/640.0*k4v[i]
                    - 92097.0/339200.0*k5v[i]
                    + 187.0/2100.0*k6v[i]
                    + 1.0/40.0*k7v[i]
                );

            double scale_theta =
                atol + rtol * max(abs(theta[i]), abs(theta5[i]));

            double scale_v =
                atol + rtol * max(abs(v[i]), abs(v5[i]));

            double e_theta =
                abs(theta5[i] - theta4) / scale_theta;

            double e_v =
                abs(v5[i] - v4) / scale_v;

            err = max(err, e_theta);
            err = max(err, e_v);
        }

        // ====================================================
        // Accept / reject
        // ====================================================
        if(err <= 1.0)
        {
            // Accept step
            theta.swap(theta5);
            v.swap(v5);

            // Adapt timestep
            double factor;

            if(err == 0.0)
                factor = 5.0;
            else
                factor =
                    0.9 * pow(1.0/err, 0.2);

            factor = min(5.0, max(0.2, factor));

            dt *= factor;

            return err;
        }
        else
        {
            // Reject step
            double factor =
                0.9 * pow(1.0/err, 0.2);

            factor = max(0.1, min(0.5, factor));

            dt *= factor;

            if(dt < 1e-8)
            {
                cerr << "WARNING: timestep became extremely small.\n";
                dt = 1e-8;
            }
        }
    }
}

// ============================================================
// ADVANCE TO TARGET TIME
//
// This is important because RK45 has variable dt.
// ============================================================
void advance_to(
    double t_target,
    double& t,
    double& dt,
    int N,
    double m,
    double K1,
    double K2,
    double A,
    const vector<double>& omega,
    vector<double>& theta,
    vector<double>& v,
    double atol,
    double rtol)
{
    while(t < t_target)
    {
        // Do not overshoot target time
        if(t + dt > t_target)
            dt = t_target - t;

        rk45_step(
            N, dt,
            m, K1, K2, A,
            omega,
            theta, v,
            atol, rtol
        );

        t += dt;
    }
}

// ============================================================
// MAIN
// ============================================================
int main()
{
    // ========================================================
    // PARAMETERS
    // ========================================================
    const int N = 1000;

    const double K1 = 10.0;
    const double K2 = 4.0;

    const double m = 4.0;
    const double A = M_PI/6.0;

    // --------------------------------------------------------
    // Time
    // --------------------------------------------------------
    const double TR = 4000.0;   // transient
    const double TW = 1400.0;   // measurement

    // Initial timestep
    double dt = 0.01;

    // RK45 tolerances
    const double atol = 1e-10;
    const double rtol = 1e-10;

    // Maximum/minimum allowed timestep
    const double dt_max = 0.02;
    const double dt_min = 1e-6;

    // --------------------------------------------------------
    // Mean-frequency sampling interval
    // --------------------------------------------------------
    const double sample_dt = 0.1;

    // ========================================================
    // ARRAYS
    // ========================================================
    vector<double> theta(N);
    vector<double> v(N);
    vector<double> omega(N);

    // Initial conditions
    uniform_real_distribution<double> Up(0.0, 2.0*M_PI);
    normal_distribution<double> Nd(0.0, 1.0);

    for(int i = 0; i < N; i++)
    {
        theta[i] = Up(rng);
        v[i] = Nd(rng);
        omega[i] = gauss(1.0);
    }

    // ========================================================
    // TRANSIENT
    // ========================================================
    double t = 0.0;

    cerr << "Starting transient...\n";

    while(t < TR)
    {
        dt = min(dt, dt_max);
        dt = max(dt, dt_min);

        double old_dt = dt;

        rk45_step(
            N, dt,
            m, K1, K2, A,
            omega,
            theta, v,
            atol, rtol
        );

        t += dt;

        if(((int)t % 10000) == 0 &&
           fabs(t - round(t)) < dt)
        {
            cerr << "Transient t = "
                 << t << " / " << TR
                 << "   dt = " << dt << "\n";
        }

        (void)old_dt;
    }

    cerr << "Transient finished.\n";

    // ========================================================
    // MEAN INSTANTANEOUS FREQUENCIES
    // ========================================================
    vector<double> v_mean(N, 0.0);

    int count = 0;

    double next_sample = t + sample_dt;
    double t_end = TR + TW;

    cerr << "Starting measurement...\n";

    while(t < t_end)
    {
        dt = min(dt, dt_max);
        dt = max(dt, dt_min);

        // Prevent crossing the sampling time
        double target = min(next_sample, t_end);

        advance_to(
            target,
            t,
            dt,
            N,
            m,
            K1,
            K2,
            A,
            omega,
            theta,
            v,
            atol,
            rtol
        );

        // Sample exactly at sample time
        if(t >= next_sample - 1e-10)
        {
            for(int i = 0; i < N; i++)
                v_mean[i] += v[i];

            count++;

            next_sample += sample_dt;
        }
    }

    cerr << "Measurement finished.\n";

    // ========================================================
    // CALCULATE MEAN FREQUENCIES
    // ========================================================
    if(count == 0)
    {
        cerr << "ERROR: No measurement samples collected.\n";
        return 1;
    }

    for(int i = 0; i < N; i++)
        v_mean[i] /= (double)count;

    cout << "Number of samples = "
         << count << "\n";

    // ========================================================
    // HISTOGRAM
    // ========================================================
    const int NBIN = 200;

    double vmin =
        *min_element(v_mean.begin(), v_mean.end());

    double vmax =
        *max_element(v_mean.begin(), v_mean.end());

    if(vmax <= vmin)
    {
        cerr << "ERROR: v_max <= v_min.\n";
        return 1;
    }

    double dv = (vmax - vmin) / NBIN;

    vector<int> hist(NBIN, 0);

    for(double x : v_mean)
    {
        int bin =
            (int)((x - vmin)/dv);

        if(bin < 0)
            bin = 0;

        if(bin >= NBIN)
            bin = NBIN - 1;

        hist[bin]++;
    }

    // ========================================================
    // NORMALIZED PROBABILITY DENSITY
    // ========================================================
    vector<double> rho(NBIN, 0.0);

    for(int i = 0; i < NBIN; i++)
    {
        rho[i] =
            (double)hist[i]
            / ((double)N * dv);
    }

    // Check normalization
    double integral = 0.0;

    for(int i = 0; i < NBIN; i++)
        integral += rho[i] * dv;

    cout << "Integral over density = "
         << integral << "\n";

    // ========================================================
    // OUTPUT
    // ========================================================
    string filename =
        "density_mean_freq_K1_10_K2_4_m4_RK45.txt";

    ofstream fout(filename);

    if(!fout)
    {
        cerr << "ERROR: Cannot open output file.\n";
        return 1;
    }

    fout << "# Mean instantaneous phase velocity density\n";
    fout << "# K1 = " << K1
         << ", K2 = " << K2
         << ", m = " << m
         << ", A = " << A << "\n";
    fout << "# v_mean rho(v_mean)\n";

    for(int i = 0; i < NBIN; i++)
    {
        double vcenter =
            vmin + (i + 0.5)*dv;

        fout << setprecision(12)
             << vcenter << " "
             << rho[i] << "\n";
    }

    fout.close();

    cout << "\nSaved density of mean frequencies.\n";
    cout << "File: " << filename << "\n";

    return 0;
}
