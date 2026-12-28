#include <bits/stdc++.h>
using namespace std;

static mt19937_64 rng(123456789ULL);

double gauss(double sigma) {
    static normal_distribution<double> nd(0.0, 1.0);
    return nd(rng) * sigma;
}

struct OP { double r1, psi1, r2, psi2; };

// Only one sin/cos pair per oscillator; second harmonic from identities.
OP order_params(const vector<double>& theta) {
    const int N = (int)theta.size();
    double c1 = 0.0, s1 = 0.0, c2 = 0.0, s2 = 0.0;
    for (double x : theta) {
        const double s = sin(x), c = cos(x);
        c1 += c; s1 += s;
        c2 += c*c - s*s;
        s2 += 2.0*s*c;
    }
    const double invN = 1.0 / N;
    c1 *= invN; s1 *= invN; c2 *= invN; s2 *= invN;
    return {hypot(c1,s1), atan2(s1,c1), hypot(c2,s2), atan2(s2,c2)};
}

struct RunningStats {
    long long n = 0;
    double mean = 0.0, M2 = 0.0;
    void add(double x) {
        ++n;
        const double d = x - mean;
        mean += d / n;
        M2 += d * (x - mean);
    }
    double stddev_population() const { return n ? sqrt(M2 / n) : 0.0; }
};

// Performs one accepted Dormand-Prince 5(4) step.
// Returns the ACTUAL accepted step h; dt is updated to the suggested next step.
double rk45_step(int N, double& dt, double m, double K1, double K2, double A,
                 const vector<double>& omega, vector<double>& theta,
                 vector<double>& v, double tol = 1e-10) {            //absolute error tolerance:- 1e-10
    constexpr double dt_max = 0.01;
    constexpr double dt_min = 1e-6;

    static vector<double> k1t,k2t,k3t,k4t,k5t,k6t,k7t;
    static vector<double> k1v,k2v,k3v,k4v,k5v,k6v,k7v;
    static vector<double> th_tmp,v_tmp,th4,v4,th5,v5;
    static vector<double> cs,sn;

    if ((int)k1t.size() != N) {
        k1t.resize(N); k2t.resize(N); k3t.resize(N); k4t.resize(N);
        k5t.resize(N); k6t.resize(N); k7t.resize(N);
        k1v.resize(N); k2v.resize(N); k3v.resize(N); k4v.resize(N);
        k5v.resize(N); k6v.resize(N); k7v.resize(N);
        th_tmp.resize(N); v_tmp.resize(N); th4.resize(N); v4.resize(N);
        th5.resize(N); v5.resize(N); cs.resize(N); sn.resize(N);
    }

    const double invN = 1.0 / N;
    const double invm = 1.0 / m;
    const double cA = cos(A), sA = sin(A);

    // Algebraically equivalent mean-field force, but avoids r/psi/atan2/hypot
    // and avoids extra sin() calls for the coupling terms.
    auto deriv = [&](const vector<double>& th, const vector<double>& vel,
                     vector<double>& dth, vector<double>& dv) {
        double C1=0.0, S1=0.0, C2=0.0, S2=0.0;
        for (int i=0; i<N; ++i) {
            const double s = sin(th[i]);
            const double c = cos(th[i]);
            sn[i]=s; cs[i]=c;
            C1 += c; S1 += s;
            C2 += c*c - s*s;
            S2 += 2.0*s*c;
        }
        C1*=invN; S1*=invN; C2*=invN; S2*=invN;

        // q = z2 * conj(z1)
        const double qR = C2*C1 + S2*S1;
        const double qI = S2*C1 - C2*S1;

        for (int i=0; i<N; ++i) {
            const double cTA = cs[i]*cA - sn[i]*sA;
            const double sTA = sn[i]*cA + cs[i]*sA;
            const double f1 = S1*cTA - C1*sTA;
            const double f2 = qI*cTA - qR*sTA;
            dth[i] = vel[i];
            dv[i] = (-vel[i] + omega[i] + K1*f1 + K2*f2) * invm;
        }
    };

    for (;;) {
        const double h = dt;
        deriv(theta,v,k1t,k1v);

        for(int i=0;i<N;i++) {
            th_tmp[i]=theta[i]+h*(1.0/5.0)*k1t[i];
            v_tmp[i]=v[i]+h*(1.0/5.0)*k1v[i];
        }
        deriv(th_tmp,v_tmp,k2t,k2v);

        for(int i=0;i<N;i++) {
            th_tmp[i]=theta[i]+h*(3.0/40.0*k1t[i]+9.0/40.0*k2t[i]);
            v_tmp[i]=v[i]+h*(3.0/40.0*k1v[i]+9.0/40.0*k2v[i]);
        }
        deriv(th_tmp,v_tmp,k3t,k3v);

        for(int i=0;i<N;i++) {
            th_tmp[i]=theta[i]+h*(44.0/45.0*k1t[i]-56.0/15.0*k2t[i]+32.0/9.0*k3t[i]);
            v_tmp[i]=v[i]+h*(44.0/45.0*k1v[i]-56.0/15.0*k2v[i]+32.0/9.0*k3v[i]);
        }
        deriv(th_tmp,v_tmp,k4t,k4v);

        for(int i=0;i<N;i++) {
            th_tmp[i]=theta[i]+h*(19372.0/6561.0*k1t[i]-25360.0/2187.0*k2t[i]+64448.0/6561.0*k3t[i]-212.0/729.0*k4t[i]);
            v_tmp[i]=v[i]+h*(19372.0/6561.0*k1v[i]-25360.0/2187.0*k2v[i]+64448.0/6561.0*k3v[i]-212.0/729.0*k4v[i]);
        }
        deriv(th_tmp,v_tmp,k5t,k5v);

        for(int i=0;i<N;i++) {
            th_tmp[i]=theta[i]+h*(9017.0/3168.0*k1t[i]-355.0/33.0*k2t[i]+46732.0/5247.0*k3t[i]+49.0/176.0*k4t[i]-5103.0/18656.0*k5t[i]);
            v_tmp[i]=v[i]+h*(9017.0/3168.0*k1v[i]-355.0/33.0*k2v[i]+46732.0/5247.0*k3v[i]+49.0/176.0*k4v[i]-5103.0/18656.0*k5v[i]);
        }
        deriv(th_tmp,v_tmp,k6t,k6v);

        for(int i=0;i<N;i++) {
            th_tmp[i]=theta[i]+h*(35.0/384.0*k1t[i]+500.0/1113.0*k3t[i]+125.0/192.0*k4t[i]-2187.0/6784.0*k5t[i]+11.0/84.0*k6t[i]);
            v_tmp[i]=v[i]+h*(35.0/384.0*k1v[i]+500.0/1113.0*k3v[i]+125.0/192.0*k4v[i]-2187.0/6784.0*k5v[i]+11.0/84.0*k6v[i]);
        }
        deriv(th_tmp,v_tmp,k7t,k7v);

        for(int i=0;i<N;i++) {
            th5[i]=theta[i]+h*(35.0/384.0*k1t[i]+500.0/1113.0*k3t[i]+125.0/192.0*k4t[i]-2187.0/6784.0*k5t[i]+11.0/84.0*k6t[i]);
            v5[i]=v[i]+h*(35.0/384.0*k1v[i]+500.0/1113.0*k3v[i]+125.0/192.0*k4v[i]-2187.0/6784.0*k5v[i]+11.0/84.0*k6v[i]);

            th4[i]=theta[i]+h*(5179.0/57600.0*k1t[i]+7571.0/16695.0*k3t[i]+393.0/640.0*k4t[i]-92097.0/339200.0*k5t[i]+187.0/2100.0*k6t[i]+1.0/40.0*k7t[i]);
            v4[i]=v[i]+h*(5179.0/57600.0*k1v[i]+7571.0/16695.0*k3v[i]+393.0/640.0*k4v[i]-92097.0/339200.0*k5v[i]+187.0/2100.0*k6v[i]+1.0/40.0*k7v[i]);
        }

        double err=0.0;
        for(int i=0;i<N;i++) {
            const double s1=tol+1e-10*max(abs(theta[i]),abs(th5[i]));   // relative error tolerance:- 1e-10
            const double s2=tol+1e-10*max(abs(v[i]),abs(v5[i]));
            err=max(err,abs(th5[i]-th4[i])/s1);
            err=max(err,abs(v5[i]-v4[i])/s2);
        }

        if(err<=1.0) {
            theta.swap(th5);
            v.swap(v5);
            double factor=0.9*pow(1.0/(err+1e-14),0.2);
            factor=min(5.0,max(0.2,factor));
            dt=clamp(h*factor,dt_min,dt_max);
            return h;
        }

        double factor=0.9*pow(1.0/(err+1e-14),0.25);
        factor=max(0.1,min(0.5,factor));
        dt=max(dt_min,h*factor);
        if(h<=dt_min) throw runtime_error("RK45 tolerance cannot be met at dt_min");
    }
}

int main() {
    const int N=10000;
    const double m=4.0, A=M_PI/6.0, K2=0.0;
    const double Kmin=0.0, Kmax=15.0, dK=0.1;
    const double dt_initial=0.01, TR=2500.0, TW=1400.0, sample_dt=0.1;

    vector<double> theta(N),v(N),omega(N);
    uniform_real_distribution<double> Up(0.0,2*M_PI);
    normal_distribution<double> Ndv(0.0,1.0);
    for(int i=0;i<N;i++){theta[i]=Up(rng);v[i]=Ndv(rng);}
    for(int i=0;i<N;i++) omega[i]=gauss(1.0);

    ofstream foutF("ho_k2_0_m4_A_pi_6_f_rk45_N.txt");
    ofstream foutB("ho_k2_0_m4_A_pi_6_b_rk45_N.txt");
    foutF<<"#K r1_mean r1_std r2_mean r2_std v_mean\n";
    foutB<<"#K r1_mean r1_std r2_mean r2_std v_mean\n";
    foutF<<setprecision(15); foutB<<setprecision(15);

    auto run_K = [&](double K1, ofstream& fout, const char* tag) {
        double dt=dt_initial, time=0.0;
        while(time<TR) time += rk45_step(N,dt,m,K1,K2,A,omega,theta,v,1e-10);

        RunningStats r1s,r2s;
        double v_sum=0.0;
        long long samples=0;
        time=0.0;
        double next_sample=0.0;
        while(time<TW) {
            time += rk45_step(N,dt,m,K1,K2,A,omega,theta,v,1e-10);
            if(time>=next_sample) {
                OP op=order_params(theta);
                r1s.add(op.r1); r2s.add(op.r2);
                v_sum += accumulate(v.begin(),v.end(),0.0);
                ++samples;
                next_sample += sample_dt;
            }
        }
        const double v_mean=v_sum/(samples*N);
        cout<<tag<<" K="<<K1<<" r1="<<r1s.mean<<" r2="<<r2s.mean<<'\n';
        fout<<K1<<' '<<r1s.mean<<' '<<r1s.stddev_population()<<' '
            <<r2s.mean<<' '<<r2s.stddev_population()<<' '<<v_mean<<'\n';
    };

    for(int i=0;i<N;i++){theta[i]=Up(rng);v[i]=Ndv(rng);}
    const int nK=(int)llround((Kmax-Kmin)/dK);
    for(int j=0;j<=nK;j++) run_K(Kmin+j*dK,foutF,"FWD");

    // Preserve the backward initialization where all the oscillators start from a fixed point (if you want a direct backward transition from the last forward stage, remove this part).
    const double frac_locked=1.0;
    const int N_locked=(int)(frac_locked*N);
    vector<int> idx(N); iota(idx.begin(),idx.end(),0); shuffle(idx.begin(),idx.end(),rng);
    for(int k=0;k<N;k++) {
        int i=idx[k];
        if(k<N_locked){theta[i]=2*M_PI;v[i]=0.0;}
        else{theta[i]=Up(rng);v[i]=0.0;}
    }

    
    for(int j=0;j<=nK;j++) run_K(Kmax-j*dK,foutB,"BWD");

    cout<<"Simulation finished\n";
}
