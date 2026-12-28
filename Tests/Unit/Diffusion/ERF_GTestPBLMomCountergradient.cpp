// Unit tests for the factor of the YSU momentum countergradient terms
// (ysu_mom_countergradient_factor, ERF_PBLMomCountergradient.H):
//  * WRF's brint where the reference wind is at least the lowest-level wind;
//  * bounded terms where the reference wind vanishes and the lowest-level wind does not. The
//    1e-4 m/s floor alone made them about 10^4 times too strong, and one 10 s step then moved
//    a calm daytime column over sloping forest from 2 to 43 m/s;
//  * finite in a column without wind or convective velocity scale.

#include <ERF_PBLMomCountergradient.H>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

using namespace amrex;

namespace {

// A calm daytime column: u* = 0.3 m/s, w* = 1.5 m/s, w_s = 1 m/s
constexpr Real ustar  = Real(0.3);
constexpr Real wstar3 = Real(3.375);
constexpr Real wscale = Real(1.0);

// |hgamu, hgamv| at the bound |(u_1, v_1)| / wspd = 1
const Real bound = Real(15.9) * ustar * ustar * wstar3;

const Real rtol = Real(16.0) * std::numeric_limits<Real>::epsilon();

} // namespace

TEST(PBLMomCountergradient, IsWRFsFactorWhereTheReferenceWindIsTheLarger)
{
    const Real wspd = Real(5.0);
    const Real expected = -bound / wspd;
    EXPECT_NEAR(ysu_mom_countergradient_factor(ustar, wspd, Real(-3.0), Real(2.0), wstar3, wscale),
                expected, rtol * std::abs(expected));
}

TEST(PBLMomCountergradient, IsBoundedWhereTheReferenceWindVanishes)
{
    const Real u_1 = Real(-0.9);
    const Real v_1 = Real(0.4);
    for (const Real wspd : {Real(0.0), Real(1.0e-4), Real(1.0e-2), Real(0.5), Real(2.0)}) {
        const Real brint = ysu_mom_countergradient_factor(ustar, wspd, u_1, v_1, wstar3, wscale);
        EXPECT_LT(brint, Real(0.0)) << "wspd = " << wspd;
        EXPECT_LE(std::hypot(brint*u_1, brint*v_1), bound * (Real(1.0) + rtol)) << "wspd = " << wspd;
    }
}

TEST(PBLMomCountergradient, IsFiniteWithoutWind)
{
    EXPECT_TRUE(std::isfinite(ysu_mom_countergradient_factor(ustar, Real(0.0), Real(0.0), Real(0.0),
                                                             wstar3, Real(0.0))));
}
