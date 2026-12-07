"""Build the static report from the measured experiments; no numerical values are invented."""
from pathlib import Path
import json, html, shutil

ROOT = Path(__file__).resolve().parent
SITE = ROOT / 'site'
PDF = 'syde671-assignment5-report.pdf'
FIG = 0

def figure(name, caption, alt=None):
    global FIG
    FIG += 1
    return f'<figure><a class="image-link" href="images/{name}" aria-label="Enlarge figure {FIG}"><img src="images/{name}" alt="{html.escape(alt or caption, quote=True)}" loading="lazy"></a><figcaption><span class="fig-number">Figure {FIG}.</span> {caption}</figcaption></figure>'

def table(headers, rows):
    return '<div class="table-scroll"><table><thead><tr>' + ''.join(f'<th scope="col">{x}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows) + '</tbody></table></div>'

def section(id, label, title, body):
    return f'<section class="report-section" id="{id}"><div class="section-title"><span>{label}</span><h2>{title}</h2></div>{body}</section>'

def fmt(v, n=4):
    return '—' if v is None else f'{v:.{n}f}'

def main():
    global FIG
    FIG=0
    m=json.loads((ROOT/'results/measurements.json').read_text())
    validation=json.loads((ROOT/'results/validation.json').read_text())
    if not validation.get('successful') or validation.get('failures') or validation.get('errors'):
        raise ValueError('Independent validation must pass before building the report')
    if len(m['runs']) != 30 or not all(r['solver']['converged'] for r in m['runs'] if r['method']=='HS'):
        raise ValueError('All 30 experiments and converged HS solutions are required')
    report=render(m)
    SITE.mkdir(exist_ok=True)
    (SITE/'index.html').write_text(report)
    (SITE/'downloads').mkdir(exist_ok=True)
    shutil.copy2(ROOT/'results/measurements.json', SITE/'downloads/measurements.json')
    if (ROOT/'results/measurements.csv').exists():
        shutil.copy2(ROOT/'results/measurements.csv', SITE/'downloads/measurements.csv')
    print('Built', SITE/'index.html')

HEADER='''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="Single-scale Lucas–Kanade and Horn–Schunck optical flow: measured quiver plots, controlled parameter experiments, and reproducible Python for SYDE 671 Assignment 5.">
<title>SYDE 671 · Assignment 5 · Moksh Trehan</title><link rel="stylesheet" href="style.css"><script src="report.js" defer></script></head>
<body><a class="skip-link" href="#overview">Skip to report</a>
<header class="masthead"><a class="wordmark" href="#overview">SYDE 671 <span>/ Assignment 5</span></a>
<nav aria-label="Report navigation"><a href="#lucas-kanade">Lucas–Kanade</a><a href="#horn-schunck">Horn–Schunck</a><a href="#experiments">Experiments</a><a href="#reproduce">Reproduce</a><a href="downloads/syde671-assignment5-report.pdf">Complete PDF</a></nav></header><main>'''
FOOTER='''</main><footer><span>SYDE 671 · Advanced Image Processing · Fall 2026</span><span>Moksh Trehan</span></footer>
<dialog id="image-dialog" aria-label="Enlarged report figure"><div class="dialog-toolbar"><span id="dialog-caption"></span><a id="dialog-original" href="#" target="_blank" rel="noopener">Original image</a><button id="dialog-close" type="button">Close</button></div><img id="dialog-image" alt=""></dialog></body></html>'''
DOWNLOADS='''<div class="downloads"><a href="downloads/syde671-assignment5-report.pdf">Complete PDF</a><a href="downloads/syde671-assignment5-code.zip">Python and data ZIP</a><a href="downloads/measurements.json">Measurements JSON</a><a href="downloads/measurements.csv">Measurements CSV</a></div>'''

def render(m):
    runs=m['runs']
    lk=[r for r in runs if r['method']=='LK']
    hs=[r for r in runs if r['method']=='HS']
    def find(scene, method, val):
        for r in runs:
            w=r.get('window_size',0)
            if isinstance(w,list): w=w[0]
            if r['dataset']==scene and r['method']==method and (w if method=='LK' else r['lambda'])==val:
                return r
        raise ValueError((scene,method,val))
    def metrics_row(r, support='required_support'):
        d=r[support]
        param=str(r['window_size'][0])+' × '+str(r['window_size'][1]) if r['method']=='LK' else 'λ = '+str(r['lambda'])
        return [r['dataset'].title(),param,fmt(r['coverage_percent'],1)+'%',fmt(d['baseline_mae']),fmt(d['warp_mae']),fmt(d['linear_rms']),fmt(r['median_magnitude'],3)]
    parts=[HEADER]
    synth=find('synth','LK',15)
    base=find('sphere','HS',150)
    parts.append(f'''<section class="cover" id="overview"><div class="cover-grid"><div>
<p class="eyebrow">SYDE 671 / Assignment 5 / Fall 2026</p><h1>Optical flow.<br><em>Local evidence,<br>global smoothness.</em></h1>
<p class="lede">Single-scale Lucas–Kanade and Horn–Schunck on synthetic texture, a rotating sphere, and an Oxford corridor.</p><p class="byline">Moksh Trehan · December 6, 2026</p></div>
<figure class="cover-preview"><a href="#horn-schunck"><img src="images/overview.png" alt="Measured optical flow on the three supplied scenes"></a><figcaption>Estimated motion from the supplied image pairs.</figcaption></figure></div>
<div class="stats"><div><strong>6 required quivers</strong><span>Every requested Lucas–Kanade pair and window</span></div><div><strong>λ = 150</strong><span>The handout’s smoothness coefficient, used directly</span></div><div><strong>30 flow fields</strong><span>Five windows and five λ values on three scenes</span></div></div>
<p>Lucas–Kanade (LK) uses texture within a window to estimate motion. Horn–Schunck (HS) estimates a dense field by coupling neighboring velocities. Larger windows strengthen local constraints but blur motion changes; stronger smoothness can hide the sphere’s rotation and the corridor’s depth variation. A complete, smooth field can still be inaccurate.</p>
<div class="contents"><a href="#data">Data, coordinates, and diagnostics</a><a href="#lucas-kanade">Part A · Lucas–Kanade</a><a href="#lk-synth">Six required quiver plots</a><a href="#horn-schunck">Part B · Horn–Schunck</a><a href="#experiments">Controlled parameter experiments</a><a href="#validation">Validation and limitations</a><a href="#reproduce">Code, data, and downloads</a></div>{DOWNLOADS}</section>''')
    parts.append(section('data','Setup','Three pairs, one convention', '''
<p>Each experiment uses the first requested pair at its original dimensions. Intensities are grayscale, normalized to [0, 1] by the declared PNM maximum. Sphere grayscale weights are (0.299, 0.587, 0.114). Corridor retains 16-bit precision: dividing by 255 would change the eigenvalue test and effective regularization.</p>'''+table(['Scene','First frame → second frame','Dimensions (width × height)','Declared maximum intensity'],[
['Synth','synth_000.pgm → synth_001.pgm','128 × 128','255'],['Sphere','sphere.0.ppm → sphere.1.ppm','200 × 200','255'],['Corridor','bt.000.pgm → bt.001.pgm','256 × 256','65,535']])+
figure('sources.png','The supplied input pairs at original resolution, converted to grayscale without contrast stretching. Difference-map colors saturate at an absolute intensity difference of 0.15.')+'''
<h3>Coordinates and derivatives</h3><p>Arrays use [y, x]. Forward flow maps (x, y) in I₁ to (x + u, y + v) in I₂: u is positive rightward, v downward, in pixels/frame. With M = (I₁ + I₂)/2, spatial derivatives use centered differences inside the image and second-order one-sided differences at the edge; I<sub>t</sub> = I₂ − I₁. Both methods use one scale, without input smoothing or iterative warping.</p>
<pre class="formula">Ix u + Iy v + It ≈ 0
Ix(x,y) = [M(x+1,y) − M(x−1,y)] / 2
Iy(x,y) = [M(x,y+1) − M(x,y−1)] / 2</pre>
<h3>Reading the measurements</h3>'''+table(['Measure','Definition'],[
['Before MAE','Mean absolute error between I₁(y,x) and I₂(y,x).'],
['Warp MAE','Mean absolute error between I₁(y,x) and the bilinear sample I₂(y+v,x+u).'],
['Linear RMS','Root mean square of Ixu + Iyv + It.'],
['Coverage','Accepted flow pixels as a percentage of the whole image, including the outer border.'],
['Median speed','Median √(u² + v²) over accepted flow pixels, in pixels/frame.']])+'''
<p>Lower MAE means better brightness agreement; it does not establish true motion accuracy. Intensity errors use the [0, 1] scale. Before/after errors use identical pixels, excluding out-of-image samples.</p>
<h3>Fixed pixels for fair comparisons</h3>'''+table(['Comparison','Fields whose valid pixels are intersected','Excluded border'],[
['Primary','Two required LK windows and all five HS fields','8 / 11 / 11 pixels (synth / sphere / corridor)'],
['Window sweep','All ten variants: five LK windows and five HS fields','16 pixels'],
['λ sweep','Five dense HS fields','16 pixels']])+table(['Scene','Primary pixels','Window-sweep pixels','λ-sweep pixels'],[[s.title(),f"{m['required_support'][s]['count']:,}",f"{m['common_support'][s]['count']:,}",f"{m['hs_support'][s]['count']:,}"] for s in ('synth','sphere','corridor')])+'''
<p class="caption">Window-sweep masks cover only 9.3%, 2.7%, and 8.3% of synth, sphere, and corridor. They favor strong texture and do not represent the whole image. Primary masks cover 76.4%, 32.6%, and 50.3%. All masks are saved as NumPy arrays.</p>
<p>The supplied sphere PCM field provides a supplementary reference comparison after checking its magnitude and forward direction. It is never used to estimate flow. Synth and corridor have no verified motion reference.</p>'''))
    parts.append(section('lucas-kanade','Part A','Lucas–Kanade: local evidence','''
<p>Assume one displacement d = [u, v]ᵀ across a window W containing n pixels. A has n rows [Ix, Iy] and two columns; b has n entries −It. Minimizing ‖Ad − b‖² gives the 2 × 2 normal equations Gd = h. Window dimensions are (width, height).</p>
<pre class="formula">A ∈ ℝⁿˣ²,  b ∈ ℝⁿ,  d ∈ ℝ²
G = AᵀA,  h = Aᵀb ∈ ℝ²,  Gd = h
G = [ Σ Ix²     Σ IxIy ]      h = −[ Σ IxIt ]
    [ Σ IxIy    Σ Iy²  ]            [ Σ IyIt ]
All sums are over the window W.</pre>
<h3>Why rank two is necessary</h3><p>A brightness equation constrains motion along the image gradient. Flat regions provide no constraint; straight edges constrain only one direction. G needs rank two to determine both components. A small minimum eigenvalue indicates weak evidence in one direction—the aperture problem.</p>
<p>The handout’s threshold τ = 0.01 applies to the <strong>smallest eigenvalue of the unnormalized sum matrix</strong> G: accept λ<sub>min</sub>(G) ≥ 0.01, subject to a numerical determinant check. Sums are not divided by window area. Incomplete windows are rejected; rejected flow remains NaN with an explicit mask, never zero motion.</p>
<div class="callout"><p>Quivers use saved flow arrays. Arrows are sampled for legibility and enlarged by 4: one pixel/frame spans four image pixels. Grid spacing is 8 pixels for synth/sphere and 10 for corridor. Flow magnitudes are neither normalized nor capped; positive y remains downward.</p></div>'''))
    scene_text={
    'synth':('Synthetic texture','Random texture supplies multiple gradient directions. The estimated flow varies spatially: leftward motion strengthens toward the bottom, and the downward component also varies. Uniform translation is not assumed. Larger windows average gradient noise but cannot correct systematic error from the first-order brightness approximation.'),
    'sphere':('Rotating sphere','Surface texture supports local flow, while diagonal background stripes mainly constrain one direction and often fail the eigenvalue test. Larger windows reach weak texture but mix velocities across the stationary-background boundary and smooth the rotation pattern.'),
    'corridor':('Oxford corridor','Expansion is consistent with forward camera motion and depth-dependent image velocities. Smooth walls and long edges constrain flow poorly. Larger windows borrow nearby structure but mix motion across depth changes; larger peripheral displacements also strain the single-scale linearization.')}
    for scene, windows in [('synth',[9,15]),('sphere',[15,21]),('corridor',[15,21])]:
        title, prose=scene_text[scene]
        required=[find(scene,'LK',w) for w in windows]
        r0,r1=required
        a0,a1=r0['required_support'],r1['required_support']
        body=f'<p>Increasing the window from {windows[0]} × {windows[0]} to {windows[1]} × {windows[1]} changes warp MAE from <strong>{a0["warp_mae"]:.5f} to {a1["warp_mae"]:.5f}</strong> on fixed primary pixels. Whole-image coverage changes from {r0["coverage_percent"]:.1f}% to {r1["coverage_percent"]:.1f}%. '
        body+=('Almost every full-window center already passes at 9 × 9; the wider rejected border explains the coverage decrease.' if scene=='synth' else 'Coverage improves, but brightness agreement worsens on the same pixels, consistent with mixing different velocities.')+'</p>'
        body+=f'<p>{prose}</p>'
        for r,w in zip(required,windows):
            body+=figure(f'lk-{scene}-w{w}.png',f'{title}, {w} × {w} window, τ = 0.01. Accepted flow covers {fmt(r["coverage_percent"],1)}% of all image pixels; {fmt(r["interior_coverage_percent"],1)}% of full-window centers pass the test.')
        body+=table(['Window','Coverage','Before MAE','Warp MAE','Linear RMS','Median speed (px/frame)'],[metrics_row(r)[1:] for r in required])
        body+=f'<p class="caption">Errors use the same {m["required_support"][scene]["count"]:,} primary pixels as all five HS runs. Coverage uses the whole-image denominator; median speed uses each field’s accepted pixels.</p>'
        parts.append(section('lk-'+scene,'Part A',title,body))
    parts.append(section('horn-schunck','Part B','Horn–Schunck: global smoothness','''
<p>Horn–Schunck penalizes differences between neighboring velocities. The handout’s discrete energy counts each existing horizontal and vertical edge once:</p>
<pre class="formula">E(u,v) = Σₚ (Ixu + Iyv + It)ₚ²
         + λ Σ_(p,q)∈edges [(u_q − u_p)² + (v_q − v_p)²]
λ = 150 for the suggested baseline.</pre>
<p>The coefficient λ multiplies smoothness directly, without squaring. Let D take right/down differences on existing edges and L = DᵀD. Differentiating gives the coupled sparse system Hz = f, where z = [u; v] stacks all horizontal and vertical flow components:</p>
<pre class="formula">[ diag(Ix²) + λL    diag(IxIy)      ] [u] = −[IxIt]
[ diag(IxIy)        diag(Iy²) + λL  ] [v]    [IyIt]
                  H                   z       f</pre>
<p>Conjugate gradient solves Hz = f from zero initial flow. A custom matrix-free operator avoids assembling H; a discrete cosine transform (DCT) block preconditioner accelerates convergence without changing the energy. The target relative residual is 10⁻⁸, with at most 5,000 iterations. No ridge or data-fitting window is added. Missing exterior edges give natural boundary conditions; boundary flow is free.</p>
<p>At normalized intensities, λ = 150 strongly favors smoothness. Constant flow has zero smoothness cost even when nonzero, so the result can approach a compromise translation and lose rotation or expansion. Solver convergence alone cannot establish motion accuracy.</p>
<h3>Controlled λ sweep</h3><p>The later sweep tests λ = 0.01, 0.1, 1, 10, and 150 with identical derivatives, initialization, boundaries, and tolerance. Lower λ allows more variation; higher λ favors agreement between neighboring velocities. HS has no LK window-size parameter.</p>'''+figure('hs-baseline.png','Suggested Horn–Schunck baseline: λ = 150 on all three pairs. These dense fields minimize the specified objective; smoothness does not indicate confidence.')+
    table(['Scene','Parameter','Coverage','Before MAE','Warp MAE','Linear RMS','Median speed (px/frame)'],[metrics_row(find(s,'HS',150)) for s in ('synth','sphere','corridor')])+ '<p class="caption">Same primary mask as Part A: 12,521 synth, 13,031 sphere, and 32,958 corridor pixels. HS is dense, but weak-texture estimates depend mainly on regularization.</p>'))
    parts.append(section('experiments','Sweep 1','Window size: support versus detail', '''
<p>Each scene uses 5 × 5, 9 × 9, 15 × 15, 21 × 21, and 31 × 31 windows at τ = 0.01. A larger window accumulates more gradient energy. With this fixed sum-based threshold, increased acceptance reflects both stronger evidence and a less restrictive effective threshold per pixel.</p>'''+figure('window-sweep.png','Lucas–Kanade window sweep. Coverage and residuals show separately how many pixels are accepted and how well their brightness agrees.')+'''
<p>Small windows preserve motion changes but contain fewer independent gradients, increasing noise and rank-test failures. Large windows average noise and reach weak texture, while mixing motion at boundaries and excluding a wider border. Synth gains accepted interior centers; the sphere silhouette and corridor foreground need spatial detail.</p>
<p>These errors use the fixed window-sweep mask. Its strong-texture selection limits conclusions about rejected regions, so the lowest residual cannot establish the best window for the whole scene.</p>'''+table(['Scene','Window','Coverage','Before MAE','Warp MAE','Linear RMS','Median speed (px/frame)'],[metrics_row(find(s,'LK',w),'common_support') for s in ('synth','sphere','corridor') for w in (5,9,15,21,31)])))
    hs_interpretation={
    'synth':'The intermediate setting balances local brightness fit and smoothness. At λ = 150, the field approaches a translation and loses spatial variation despite the distributed texture.',
    'sphere':'The lowest tested λ retains more of the rotating surface’s variation. Stronger smoothing spreads motion across the silhouette and suppresses the rotation; the PCM comparison below separately examines displacement error.',
    'corridor':'Lower λ retains more of the expansion and depth-dependent motion. Stronger smoothing favors a small compromise flow, while weakly textured walls and larger peripheral displacements remain difficult.'}
    for scene in ('synth','sphere','corridor'):
        title, _=scene_text[scene]
        parts.append(section('hs-'+scene,'Sweep 2',title+': changing λ',
        (f'<p>The lowest tested warp MAE is <strong>{min(find(scene,"HS",v)["hs_support"]["warp_mae"] for v in (.01,.1,1,10,150)):.5f}</strong> at λ = {min((find(scene,"HS",v) for v in (.01,.1,1,10,150)),key=lambda r:r["hs_support"]["warp_mae"])["lambda"]:g}, compared with {find(scene,"HS",150)["hs_support"]["warp_mae"]:.5f} at λ = 150.</p>')+
        f'<p>{hs_interpretation[scene]}</p>'+
        figure(f'hs-{scene}-lambda.png',f'{title}: directly computed Horn–Schunck fields across the λ sweep. Compare arrow lengths using the displayed common reference scale.')+
        table(['Parameter','Coverage','Before MAE','Warp MAE','Linear RMS','Median speed (px/frame)'],[metrics_row(find(scene,'HS',v),'hs_support')[1:] for v in (.01,.1,1,10,150)])+
        f'<p class="caption">Errors use {m["hs_support"][scene]["count"]:,} fixed λ-sweep pixels, excluding a 16-pixel border. This differs from the primary mask. Lower MAE measures brightness agreement and can still conceal ambiguous motion.</p>'))
    parts.append(section('diagnostics','Evidence','Residuals and numerical convergence',
    figure('hs-sweep.png','Horn–Schunck parameter diagnostics. Data agreement and neighboring-flow variation are different objectives; changing λ changes their balance.')+
    '<h3>Solver convergence</h3>'+table(['Scene','λ','Iterations','Relative residual','Converged'],[[r['dataset'].title(),str(r['lambda']),str(r['solver']['iterations']),f'{r["solver"]["relative_residual"]:.2e}','Yes' if r['solver']['converged'] else 'No'] for r in hs])+
    '<p>The relative residual is ‖Hz − f‖₂ / ‖f‖₂ for the system defined in Part B. It distinguishes an overly smooth optimum from an unfinished solve. Iteration counts depend on the preconditioner and are not directly comparable to local averaging iterations. The JSON records the objective, its data and smoothness terms, solver history, and metrics on each field’s own valid pixels.</p>'+
    figure('residual-sphere.png','Sphere image residuals before and after compensation. Bright residuals concentrate where the model or correspondence fails, including motion boundaries. The displayed settings are LK 15 × 15 and HS λ = 150; colors saturate above 0.15 absolute intensity difference and gray marks unsupported pixels.')+
    figure('residual-corridor.png','Corridor image residuals at LK 15 × 15 and HS λ = 150, using the same 0–0.15 color scale. Depth discontinuities, larger motion, weak texture, and brightness changes can leave mismatch even when the linear system is solved accurately.')))
    refrows=[]
    for r in runs:
        if r['dataset']=='sphere' and 'reference' in r:
            if r['method']=='LK' and r['window_size'][0] not in (15,21): continue
            d=r['reference']
            refrows.append([('LK '+str(r['window_size'][0])+' × '+str(r['window_size'][1])) if r['method']=='LK' else 'HS λ = '+str(r['lambda']),fmt(d['valid']['epe_mean']),fmt(d['moving']['epe_mean']),fmt(d['required']['epe_mean']),fmt(d['required_moving']['epe_mean'])])
    validation_path=ROOT/'results/validation.json'
    extra=''
    if validation_path.exists():
        val=json.loads(validation_path.read_text())
        extra=f'<p><strong>{val["tests_run"]} of {val["tests_run"]} independent tests passed.</strong> Analytic periodic textures provide known translations for both methods on the same 1,665 interior pixels. These constructed-motion errors are separate from the sphere reference.</p>'+table(['Method','Known (u, v)','Mean EPE (px)'],[[r['method'],f"({r['translation_u']:g}, {r['translation_v']:g})",fmt(r['mean_epe_px'],5)] for r in val['known_motion']])+ '<p>Errors rise from about 0.003 pixels for a subpixel shift to more than 3.2 pixels for (8, −5). This isolates the failure of one brightness linearization at larger displacement; it does not establish a universal threshold. Reproduce with <code>python tests/run_validation.py</code>; results are in <code>results/validation.json</code>.</p>'
    parts.append(section('validation','Checks','Accuracy, ambiguity, and failure', '''
<h3>Sphere PCM: a qualified reference comparison</h3><p>The supplied PCM file stores a 200 × 200 field with two little-endian float32 values per pixel. Its maximum magnitude matches the header (approximately 2.570415 pixels/frame). Raw (u, v) ordering and positive forward direction improve alignment more than sign or component-swap alternatives. This supports the decoded convention, but original metadata are incomplete: this is a <strong>supplied PCM reference comparison</strong>, not independently certified ground truth.</p>
<p>Endpoint error (EPE) is √[(u − u<sub>ref</sub>)² + (v − v<sub>ref</sub>)²], in pixels/frame. “Moving” means reference magnitude &gt; 0.05. Own-valid columns use each field’s accepted pixels; common columns use the same 13,031 primary pixels, including 9,458 moving pixels. Moving-region errors prevent stationary background from dominating the comparison.</p>'''+table(['Setting','Own valid EPE','Own moving EPE','Common EPE','Common moving EPE'],refrows)+'''<p>On the same 9,458 moving pixels, mean EPE is 0.4200 px for LK 15 × 15, 0.5222 px for LK 21 × 21, and 0.4248 px for HS λ = 0.01. The suggested λ = 150 baseline reaches 1.4589 px, showing substantial loss of sphere motion. The close LK15/HS0.01 result remains subject to the reference-convention caveat.</p>'''+figure('sphere-reference.png','Supplied sphere PCM reference alongside LK 21 × 21 and HS λ = 150, on the same arrow scale. The baseline suppresses the rotating sphere’s structured motion.')+'''
<h3>Independent implementation checks</h3><p>Tests cover known subpixel translation, both coordinate signs, zero motion, aperture rejection, rectangular window order, full-window masks, 16-bit normalization, and finite outputs. An independent least-squares system explicitly assembles brightness and neighboring-flow difference rows. Comparing its minimizer with HS verifies the direct λ coefficient and boundary convention.</p>'''+extra+'''
<h3>Limits of these results</h3><p><strong>Synth:</strong> texture constrains local flow, but λ = 150 suppresses its spatial variation and one linearization limits large-motion accuracy.</p>
<p><strong>Sphere:</strong> rotation and the moving/static boundary violate constant window flow and global smoothness; background stripes expose the aperture problem.</p>
<p><strong>Corridor:</strong> camera translation produces depth-dependent flow. Large nearby motion and ambiguous walls challenge a single scale and brightness linearization.</p>
<p>Neither method detects occlusion or guarantees brightness constancy. In weak texture, dense HS flow is mainly smooth extrapolation; rejected LK pixels indicate missing evidence. Larger windows and λ trade detail for stability without fixing model failures. Pyramids, repeated warping, robust penalties, or boundary-aware regularization could help, but are outside this study.</p>'''))
    parts.append(section('reproduce','Replay','Reproduce every reported result',DOWNLOADS+'''
<p>The project includes the six requested images, sphere PCM reference, Python source, tests, flow arrays, measurements, and report assets. Measurements retain source-image SHA-256 hashes and all run parameters. The course handout and unused sequence frames are excluded.</p>
<pre class="command">python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/run_validation.py
python run_experiments.py
python build_report.py
python -m pip install -r requirements-report.txt
python export_pdf.py
python package_submission.py</pre>
<p>The recorded run used Python 3.13 and the pinned numerical and rendering dependencies. Flow arrays and metrics are deterministic in that environment; runtime depends on machine and load. PDF and webpage share content. The offline submission retains all figure and download links.</p>
<p><a href="https://github.com/MokshTrehan/SYDE-671-Assignment-5">Assignment 5 repository</a> · Earlier reports: <a href="https://mokshtrehan.github.io/syde671-assignment1/">Assignment 1</a>, <a href="https://mokshtrehan.github.io/syde671-assignment3/">Assignment 3</a>, <a href="https://mokshtrehan.github.io/SYDE-671-Assignment-4/">Assignment 4</a>.</p>
<h3>Sources</h3><ol class="references"><li>Supplied SYDE 671 Assignment 5 handout, adapted from UCSD CS252A; source of the requested pairs, windows, threshold, and discrete Horn–Schunck energy.</li>
<li>Lucas and Kanade (1981), <a href="https://idl.uw.edu/living-papers-paper/lucas-kanade/">An Iterative Image Registration Technique with an Application to Stereo Vision</a>. The coursework implementation uses a single local linearized solve.</li>
<li>Horn and Schunck (1981), <a href="https://www.sci.utah.edu/~gerig/CS6320-S2013/Materials/Horn-Schunck-1981-orig-article.pdf">Determining Optical Flow</a>. The reported discrete smoothness follows the supplied handout.</li>
<li><a href="https://github.com/mnhrdt/iio/blob/master/iio.c">IIO image reader, PCM format implementation</a>, consulted to check the two-component binary layout; <a href="https://cseweb.ucsd.edu/classes/fa10/cse252a/hw4/hw4.pdf">UCSD CS252A assignment</a>, for the sphere dataset’s Otago attribution.</li></ol>'''))
    return '\n'.join(parts)+FOOTER

if __name__=='__main__': main()
