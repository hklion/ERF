// Between Noah-MP calls (NOAH_TIMESTEP > the ERF step) the surface stress must follow the
// current wind through a held drag coefficient. A stress held fixed instead drives the
// near-surface wind through zero, and the reversal grows from one call to the next.
#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "ERF_NOAHMP_HeldStress.H"

using amrex::Real;
using noahmp_held_stress::Stress;

namespace
{

const Real rel_tol = Real(100.0) * std::numeric_limits<Real>::epsilon();

// Noah-MP's own formula (kinematic): -C_d max(|U|, 1) U
Stress noahmp_stress (Real cd, Real u, Real v)
{
    const Real speed = std::max(std::sqrt(u*u + v*v), Real(1.0));
    return {-cd*speed*u, -cd*speed*v};
}

} // namespace

// Motivation: with the wind Noah-MP saw, the held coefficient must give back its stress, so
// nothing jumps on the step after a call. Covers winds below its 1 m/s floor.
TEST(NoahMPHeldStress, UnchangedWindGivesBackNoahMPsStress)
{
    const Real cd = Real(0.04);
    for (const auto& w : {Stress{Real(12.0), Real(-5.0)}, Stress{Real(-0.3), Real(0.2)},
                          Stress{Real(0.0), Real(1.0)},   Stress{Real(1.0e-3), Real(0.0)}}) {
        const Stress tau = noahmp_stress(cd, w.tau_ew, w.tau_ns);
        const Real held = noahmp_held_stress::drag_coefficient(tau.tau_ew, tau.tau_ns, w.tau_ew, w.tau_ns);
        EXPECT_NEAR(held, cd, cd*rel_tol);
        const Stress back = noahmp_held_stress::stress_on_wind(held, w.tau_ew, w.tau_ns, {});
        EXPECT_NEAR(back.tau_ew, tau.tau_ew, std::abs(tau.tau_ew)*rel_tol);
        EXPECT_NEAR(back.tau_ns, tau.tau_ns, std::abs(tau.tau_ns)*rel_tol);
    }
}

// Motivation: the stress must turn with the wind and never add to it.
TEST(NoahMPHeldStress, StressOpposesTheCurrentWind)
{
    const Stress tau = noahmp_stress(Real(0.04), Real(10.0), Real(0.0));
    const Real held = noahmp_held_stress::drag_coefficient(tau.tau_ew, tau.tau_ns, Real(10.0), Real(0.0));
    for (const Real u : {Real(-20.0), Real(-0.5), Real(3.0)}) {
        for (const Real v : {Real(-7.0), Real(0.1), Real(15.0)}) {
            const Stress now = noahmp_held_stress::stress_on_wind(held, u, v, tau);
            EXPECT_LT(now.tau_ew*u + now.tau_ns*v, Real(0.0));
            EXPECT_NEAR(now.tau_ew*v, now.tau_ns*u, std::abs(now.tau_ew*v)*rel_tol);
        }
    }
    const Stress calm = noahmp_held_stress::stress_on_wind(held, Real(0.0), Real(0.0), tau);
    EXPECT_EQ(calm.tau_ew, Real(0.0));
    EXPECT_EQ(calm.tau_ns, Real(0.0));
}

// Motivation: a stress along the wind cannot come from drag; it must not become a push.
TEST(NoahMPHeldStress, CoefficientIsNeverNegative)
{
    EXPECT_EQ(noahmp_held_stress::drag_coefficient(Real(0.5), Real(0.0), Real(10.0), Real(0.0)), Real(0.0));
}

// Motivation: cells Noah-MP did not process keep lsm_undefined, which sends the surface
// layer to its MOST stress. Without a coefficient the stress in place is kept: calm air at
// the call, and a restart from a checkpoint that predates the coefficient.
TEST(NoahMPHeldStress, UndefinedAndCalmCellsKeepTheStressInPlace)
{
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    EXPECT_EQ(noahmp_held_stress::drag_coefficient(lsm_undefined, Real(0.1), Real(5.0), Real(5.0)), lsm_undefined);
    EXPECT_EQ(noahmp_held_stress::drag_coefficient(Real(0.1), lsm_undefined, Real(5.0), Real(5.0)), lsm_undefined);
    EXPECT_EQ(noahmp_held_stress::drag_coefficient(nan, Real(0.1), Real(5.0), Real(5.0)), lsm_undefined);
    EXPECT_EQ(noahmp_held_stress::drag_coefficient(Real(0.0), Real(0.0), Real(0.0), Real(0.0)), lsm_undefined);

    const Stress water = noahmp_held_stress::stress_on_wind(lsm_undefined, Real(5.0), Real(5.0),
                                                            {lsm_undefined, lsm_undefined});
    EXPECT_EQ(water.tau_ew, lsm_undefined);
    EXPECT_EQ(water.tau_ns, lsm_undefined);
    const Stress kept = noahmp_held_stress::stress_on_wind(lsm_undefined, Real(5.0), Real(5.0),
                                                           {Real(-0.2), Real(0.1)});
    EXPECT_EQ(kept.tau_ew, Real(-0.2));
    EXPECT_EQ(kept.tau_ns, Real(0.1));
}

// Motivation: the failure itself, in a slab of depth h slowed by drag alone, with C_d of a
// forest, a 900 s land step and a 10 s atmosphere step. The held stress reverses the wind
// and grows; the held coefficient only slows it.
TEST(NoahMPHeldStress, LongLandStepSlowsTheWindInsteadOfReversingIt)
{
    const Real cd = Real(0.04), h = Real(200.0), dt = Real(10.0), u0 = Real(15.0);
    const int steps_per_call = 90;
    Real u_stress = u0, u_drag = u0;
    Stress held_stress{Real(0.0), Real(0.0)};
    Real held_drag = Real(0.0);
    for (int n = 0; n < 3*steps_per_call; ++n) {
        if (n % steps_per_call == 0) {
            held_stress = noahmp_stress(cd, u_stress, Real(0.0));
            const Stress tau = noahmp_stress(cd, u_drag, Real(0.0));
            held_drag = noahmp_held_stress::drag_coefficient(tau.tau_ew, tau.tau_ns, u_drag, Real(0.0));
        }
        u_stress += dt/h * held_stress.tau_ew;
        const Real before = u_drag;
        u_drag += dt/h * noahmp_held_stress::stress_on_wind(held_drag, u_drag, Real(0.0), {}).tau_ew;
        ASSERT_GT(u_drag, Real(0.0));
        ASSERT_LT(u_drag, before);
    }
    EXPECT_GT(std::abs(u_stress), Real(10.0)*u0);
    EXPECT_LT(u_drag, u0);
}
