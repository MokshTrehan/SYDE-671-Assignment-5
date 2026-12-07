"""Independent mathematical checks for the single-scale optical-flow implementation.

Run from assignment5: python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optical_flow import gradients, horn_schunck, load_gray, lucas_kanade, optical_flow


def quadratic_pair(height=41, width=47, u=0.25, v=-0.4):
    y, x = np.mgrid[:height, :width].astype(float)
    x -= (width - 1) / 2
    y -= (height - 1) / 2
    def texture(a, b):
        return .4 + .0002*a*a + .0003*b*b + .0001*a*b
    return texture(x, y), texture(x-u, y-v), x, y


def independent_gradient(a):
    """Explicit three-point derivatives, including one-sided boundaries."""
    gx, gy = np.empty_like(a), np.empty_like(a)
    gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2
    gx[:, 0] = (-3*a[:, 0]+4*a[:, 1]-a[:, 2])/2
    gx[:, -1] = (3*a[:, -1]-4*a[:, -2]+a[:, -3])/2
    gy[1:-1] = (a[2:]-a[:-2])/2
    gy[0] = (-3*a[0]+4*a[1]-a[2])/2
    gy[-1] = (3*a[-1]-4*a[-2]+a[-3])/2
    return gx, gy


def dense_hs_solution(a, b, lam):
    """Independent small-grid least-squares construction from the stated energy."""
    h, w = a.shape
    n = h*w
    gx, gy = independent_gradient((a+b)/2)
    data = np.zeros((n, 2*n))
    data[np.arange(n), np.arange(n)] = gx.ravel()
    data[np.arange(n), n+np.arange(n)] = gy.ravel()
    edges = []
    for y in range(h):
        for x in range(w):
            p = y*w+x
            for yy, xx in ((y+1, x), (y, x+1)):
                if yy<h and xx<w:
                    row = np.zeros(n)
                    row[p], row[yy*w+xx] = -1, 1
                    edges.append(row)
    d = np.array(edges)
    smooth = np.zeros((2*len(edges), 2*n))
    smooth[:len(edges), :n] = d
    smooth[len(edges):, n:] = d
    design = np.vstack((data, np.sqrt(lam)*smooth))
    rhs = np.r_[-(b-a).ravel(), np.zeros(2*len(edges))]
    fit = np.linalg.lstsq(design, rhs, rcond=None)[0]
    return fit[:n].reshape(h,w), fit[n:].reshape(h,w), design, rhs


class TestImageAndDerivativeConventions(unittest.TestCase):
    def test_pgm_16_bit_uses_declared_maxval(self):
        samples = np.array([[0, 1, 512], [1023, 256, 1000], [24, 512, 0]], dtype='>u2')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'16bit.pgm'
            p.write_bytes(b'P5\n3 3\n1023\n'+samples.tobytes())
            got = load_gray(p)
        np.testing.assert_allclose(got, samples.astype(float)/1023, atol=1e-15)

    def test_quadratic_derivatives_and_temporal_sign(self):
        a,b,x,y = quadratic_pair()
        gx,gy,gt = gradients(a,b)
        np.testing.assert_allclose(gx, .0004*(x-.125)+.0001*(y+.2), atol=3e-15)
        np.testing.assert_allclose(gy, .0006*(y+.2)+.0001*(x-.125), atol=3e-15)
        np.testing.assert_allclose(gx*.25+gy*(-.4)+gt, 0, atol=3e-15)


class TestLucasKanade(unittest.TestCase):
    def test_known_two_dimensional_subpixel_motion(self):
        a,b,_,_ = quadratic_pair()
        got = lucas_kanade(a,b,(15,15),threshold=1e-5)
        self.assertGreater(got['valid'].sum(), 100)
        np.testing.assert_allclose(got['u'][got['valid']], .25, atol=2e-10)
        np.testing.assert_allclose(got['v'][got['valid']], -.4, atol=2e-10)
        self.assertTrue(np.isnan(got['u'][~got['valid']]).all())
        self.assertTrue(np.isnan(got['v'][~got['valid']]).all())

    def test_aperture_problem_rejects_rank_one_patches(self):
        y,x = np.mgrid[:31,:35]
        a = .2+.01*x
        b = a-.003
        got = lucas_kanade(a,b,(9,9),threshold=.01)
        self.assertFalse(got['valid'].any())
        self.assertTrue(np.isnan(got['u']).all())

    def test_flat_image_rejects_rank_zero(self):
        a = np.full((31,35), .4)
        got = lucas_kanade(a,a,(9,9),threshold=.01)
        self.assertFalse(got['valid'].any())

    def test_rectangular_window_width_height_and_full_support(self):
        a,b,_,_ = quadratic_pair()
        got = lucas_kanade(a,b,(7,3),threshold=1e-9)
        expected = np.zeros(a.shape,dtype=bool)
        expected[1:-1,3:-3] = True
        np.testing.assert_array_equal(got['interior'],expected)
        # Compare a central window to explicit least squares and eigendecomposition.
        gx,gy = independent_gradient((a+b)/2)
        yy,xx = 20,23
        roi=np.s_[yy-1:yy+2,xx-3:xx+4]
        design=np.column_stack((gx[roi].ravel(),gy[roi].ravel()))
        expected_flow=np.linalg.lstsq(design,-(b-a)[roi].ravel(),rcond=None)[0]
        eig=np.linalg.eigvalsh(design.T@design)[0]
        np.testing.assert_allclose([got['u'][yy,xx],got['v'][yy,xx]],expected_flow,atol=1e-11)
        self.assertAlmostEqual(got['lambda_min'][yy,xx],eig,places=14)
        # The threshold applies to summed, not area-normalized, eigenvalues.
        threshold=.5*(eig+eig/(7*3))
        self.assertTrue(lucas_kanade(a,b,(7,3),threshold=threshold)['valid'][yy,xx])
        self.assertFalse(lucas_kanade(a,b,(7,3),threshold=eig*1.01)['valid'][yy,xx])

    def test_wrapper_matches_primary_function(self):
        a,b,_,_ = quadratic_pair()
        got = lucas_kanade(a,b,(9,9),threshold=1e-5)
        u,v = optical_flow(a,b,(9,9),threshold=1e-5)
        np.testing.assert_allclose(u,got['u'],equal_nan=True)
        np.testing.assert_allclose(v,got['v'],equal_nan=True)


class TestHornSchunck(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(671)
        self.a=.2+.5*rng.random((5,6))
        self.b=self.a+.02*rng.normal(size=self.a.shape)

    def test_zero_temporal_difference(self):
        got=horn_schunck(self.a,self.a,lam=150)
        np.testing.assert_allclose(got['u'],0,atol=1e-14)
        np.testing.assert_allclose(got['v'],0,atol=1e-14)

    def test_exact_discrete_energy_minimizer_including_lambda150(self):
        for lam in (.01,1,150):
            with self.subTest(lam=lam):
                eu,ev,design,rhs=dense_hs_solution(self.a,self.b,lam)
                got=horn_schunck(self.a,self.b,lam=lam,tol=1e-10,maxiter=5000)
                np.testing.assert_allclose(got['u'],eu,atol=2e-8,rtol=2e-7)
                np.testing.assert_allclose(got['v'],ev,atol=2e-8,rtol=2e-7)
                f=np.r_[got['u'].ravel(),got['v'].ravel()]
                normal=design.T@(design@f-rhs)
                self.assertLess(np.linalg.norm(normal),1e-8)
                self.assertLessEqual(np.linalg.norm(design@f-rhs),np.linalg.norm(rhs)+1e-12)

    def test_rank_one_data_recovers_observable_normal_motion(self):
        # Exact binary fractions guarantee Iy is exactly zero. Smoothness does
        # not determine the constant tangent component, but the normal motion
        # has a valid zero-energy solution and must not be lost by the solver.
        _,x=np.mgrid[:15,:17]
        a=.25+x/64
        b=a-1/256
        got=horn_schunck(a,b,lam=150,tol=1e-8,maxiter=100)
        self.assertTrue(got['diagnostics']['converged'])
        np.testing.assert_allclose(got['u'],.25,atol=1e-8)
        self.assertTrue(np.isfinite(got['v']).all())
        self.assertLess(got['diagnostics']['total_energy'],1e-12)

    def test_intensity_and_lambda_scaling_invariance(self):
        reference=horn_schunck(self.a,self.b,lam=.1,tol=1e-10)
        factor=.3
        scaled=horn_schunck(factor*self.a,factor*self.b,lam=.1*factor**2,tol=1e-10)
        np.testing.assert_allclose(reference['u'],scaled['u'],atol=1e-8,rtol=1e-7)
        np.testing.assert_allclose(reference['v'],scaled['v'],atol=1e-8,rtol=1e-7)


def periodic_pair(u, v, shape=(53,61)):
    """Sample two continuous periodic textures; motion is known independently."""
    y,x=np.mgrid[:shape[0],:shape[1]]
    def signal(a,b):
        return .45+.20*np.sin(.22*a+.17)+.18*np.cos(.27*b+.31)
    return signal(x,y),signal(x-u,y-v)


def known_motion_diagnostics():
    out=[]
    for u,v in ((.3,-.2),(3.,-2.),(8.,-5.)):
        a,b=periodic_pair(u,v)
        for method,result in (
            ('Lucas-Kanade 15x15',lucas_kanade(a,b,(15,15),threshold=.01)),
            ('Horn-Schunck lambda150',horn_schunck(a,b,lam=150,tol=1e-9)),
        ):
            # Same interior support for both methods, excluding derivative edges.
            support=np.zeros(a.shape,dtype=bool);support[8:-8,8:-8]=True
            support &= result['valid']
            epe=np.hypot(result['u'][support]-u,result['v'][support]-v)
            out.append(dict(method=method,translation_u=u,translation_v=v,
                            evaluated_pixels=int(support.sum()),mean_epe_px=float(epe.mean()),
                            median_epe_px=float(np.median(epe)),max_epe_px=float(epe.max())))
    return out


class TestAnalyticPeriodicTranslation(unittest.TestCase):
    def test_small_motion_on_independently_sampled_periodic_texture(self):
        a,b=periodic_pair(.3,-.2)
        for result in (lucas_kanade(a,b,(15,15),threshold=.01),
                       horn_schunck(a,b,lam=150,tol=1e-9)):
            support=np.zeros(a.shape,dtype=bool);support[8:-8,8:-8]=True
            support &= result['valid']
            self.assertGreater(support.sum(),1000)
            error=np.hypot(result['u'][support]-.3,result['v'][support]+.2)
            self.assertLess(float(np.mean(error)),.02)


if __name__ == '__main__':
    unittest.main()
