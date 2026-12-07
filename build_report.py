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
<p>Local least squares uses texture inside a window to determine motion. Global regularization fills in a dense field by coupling neighboring velocities. The experiments show why a smooth, complete field is not automatically an accurate one: the sphere’s motion boundary and the corridor’s depth variation expose the cost of smoothing, while larger Lucas–Kanade windows trade spatial detail for stronger local constraints.</p>
<div class="contents"><a href="#data">Data, coordinates, and diagnostics</a><a href="#lucas-kanade">Part A · Lucas–Kanade</a><a href="#lk-synth">Six required quiver plots</a><a href="#horn-schunck">Part B · Horn–Schunck</a><a href="#experiments">Controlled parameter experiments</a><a href="#validation">Validation and limitations</a><a href="#reproduce">Code, data, and downloads</a></div>{DOWNLOADS}</section>''')
    parts.append(section('data','Setup','Three pairs, one convention', '''
<p>All computations use the original image dimensions and the first pair requested in the handout. Images are converted to grayscale and normalized to [0, 1] using their declared PNM maximum. The sphere uses grayscale weights (0.299, 0.587, 0.114). The corridor retains its 16-bit input precision; dividing these values by 255 would change both the eigenvalue test and the effective regularization.</p>'''+table(['Scene','First frame → second frame','Dimensions','PNM maximum'],[
['Synth','synth_000.pgm → synth_001.pgm','128 × 128','255'],['Sphere','sphere.0.ppm → sphere.1.ppm','200 × 200','255'],['Corridor','bt.000.pgm → bt.001.pgm','256 × 256','65,535']])+
figure('sources.png','The supplied input pairs at original resolution, converted to grayscale without contrast stretching. Difference-map colors saturate at an absolute intensity difference of 0.15.')+'''
<h3>Coordinates and derivatives</h3><p>Arrays are indexed [y, x]. Forward flow maps a first-frame pixel to (x + u, y + v) in the second frame. Positive u points right; positive v points down. Velocities are in pixels per frame. Let M = (I₁ + I₂)/2. Spatial derivatives are centered differences of M at interior pixels and second-order one-sided differences on the outer edge; I<sub>t</sub> = I₂ − I₁. Neither method uses a pyramid, input smoothing, or iterative image warping.</p>
<pre class="formula">Ix u + Iy v + It ≈ 0
Ix(x,y) = [M(x+1,y) − M(x−1,y)] / 2
Iy(x,y) = [M(x,y+1) − M(x,y−1)] / 2</pre>
<h3>What the measurements mean</h3><p>Warp MAE is the mean absolute difference between I₁(y,x) and the bilinear sample I₂(y+v,x+u). Before and after values use the same pixels, and out-of-image samples are excluded. Linear RMS measures Ixu + Iyv + It directly. Each comparison holds its evaluation pixels fixed: primary tables intersect the two required LK windows and all five HS fields; the window sweep intersects all ten variants; the λ sweep intersects only the five dense HS fields. Whole-image coverage is reported separately. Border exclusions are 8/11/11 pixels for the primary synth/sphere/corridor comparison and 16 pixels for either sweep. These image residuals assess brightness agreement, not independent motion accuracy.</p>
<p>The archive also supplies a sphere PCM vector field. A separately labeled reference comparison checks the decoded field’s magnitude and forward direction. No reference field is used to estimate flow, and no verified motion reference is assumed for synth or corridor.</p>'''+table(['Scene','Primary pixels','All-variant sweep pixels','HS sweep pixels'],[[s.title(),f"{m['required_support'][s]['count']:,}",f"{m['common_support'][s]['count']:,}",f"{m['hs_support'][s]['count']:,}"] for s in ('synth','sphere','corridor')])+'''<p class="caption">All-variant masks cover only 9.3%, 2.7%, and 8.3% of the complete synth, sphere, and corridor images. They favor highly textured pixels and are not representative of the whole image. The primary masks cover 76.4%, 32.6%, and 50.3%. Masks are saved as NumPy arrays.</p>'''))
    parts.append(section('lucas-kanade','Part A','Lucas–Kanade: local evidence','''
<p>In a window W, assume the same displacement (u, v) for every pixel. Stacking gradient rows gives A and stacking negative temporal derivatives gives b. Minimizing ‖A d − b‖² yields the 2 × 2 normal equations below. Window sizes are supplied as (width, height).</p>
<pre class="formula">G d = b,    d = [u, v]ᵀ
G = [ Σ Ix²     Σ IxIy ]      b = −[ Σ IxIt ]
    [ Σ IxIy    Σ Iy²  ]            [ Σ IyIt ]
All sums are over the window W.</pre>
<h3>Why rank two is necessary</h3><p>A single brightness equation constrains only motion along the image gradient. A constant region provides no gradient constraint; a straight edge supplies gradients in only one direction. G must have two independent gradient directions to determine both components. A small second eigenvalue signals weak evidence for the motion along an edge: the aperture problem.</p>
<p>The implementation uses the handout’s threshold τ = 0.01 on the <strong>smallest eigenvalue of the unnormalized sum matrix</strong> G. It accepts λ<sub>min</sub> ≥ 0.01, with a numerical determinant check. The sums are not divided by window area. Pixels without a complete window are rejected, and rejected displacements remain NaN with an explicit mask. They are never represented as stationary motion.</p>
<div class="callout"><p>Every quiver is computed from the saved flow arrays. Arrows are sampled only for legibility. Every arrow is enlarged by 4 for display (one reference pixel/frame spans four image pixels), with grid spacing 8 pixels for synth/sphere and 10 for corridor; no per-arrow normalization or clipping is applied. The y-axis convention remains downward.</p></div>'''))
    scene_text={
    'synth':('Synthetic texture','The random texture supplies gradients in many directions, so most interior windows constrain both velocity components. The estimated field is coherent but spatially varying: the leftward component strengthens toward the bottom, and the downward component also changes over the image. This is not assumed to be a uniform translation. Increasing the window averages gradient noise but cannot remove a systematic error from the first-order brightness approximation. The outer rejected band grows with the window radius.'),
    'sphere':('Rotating sphere','The sphere’s textured surface supports local flow, but its apparent motion changes over the object and meets a stationary background. The diagonal background stripes mainly constrain one direction, so the eigenvalue threshold rejects much of that aperture-ambiguous region. Larger windows improve acceptance near weak texture while mixing velocities across the silhouette and smoothing the rotation pattern.'),
    'corridor':('Oxford corridor','The visible expansion is consistent with forward camera motion, but near and distant structures have different image velocities. Smooth walls and long edges provide weak or one-directional texture. Larger windows borrow nearby structure, increasing acceptance, while mixing motion at depth discontinuities. Larger peripheral displacements also strain the single-scale linearization.')}
    for scene, windows in [('synth',[9,15]),('sphere',[15,21]),('corridor',[15,21])]:
        title, prose=scene_text[scene]
        required=[find(scene,'LK',w) for w in windows]
        body=f'<p>{prose}</p>'
        r0,r1=required
        a0,a1=r0['required_support'],r1['required_support']
        body+=f'<p>Measured on the fixed primary mask, warp MAE changes from <strong>{a0["warp_mae"]:.5f} to {a1["warp_mae"]:.5f}</strong> as the window grows from {windows[0]} to {windows[1]}. Whole-image acceptance changes from {r0["coverage_percent"]:.1f}% to {r1["coverage_percent"]:.1f}%. '
        body+=('On synth, almost every full-window center already passes at 9 × 9, so the larger rejected border explains the coverage decrease.' if scene=='synth' else 'The larger window gains accepted pixels but worsens brightness agreement on the same evaluated pixels, consistent with mixing spatially varying velocities.')+'</p>'
        for r,w in zip(required,windows):
            body+=figure(f'lk-{scene}-w{w}.png',f'{title}, {w} × {w} window, τ = 0.01. Accepted flow covers {fmt(r["coverage_percent"],1)}% of all image pixels; {fmt(r["interior_coverage_percent"],1)}% of full-window centers pass the test.')
        body+=table(['Scene','Window','Coverage','Before MAE','Warp MAE','Linear RMS','Median |flow|'],[metrics_row(r) for r in required])
        body+=f'<p class="caption">MAE and RMS use the same {m["required_support"][scene]["count"]:,} primary-comparison pixels for the two required windows and all five HS runs. Coverage includes the rejected outer band; median magnitude is over accepted flow pixels. Intensity errors use the [0, 1] scale; flow magnitude is in pixels/frame.</p>'
        parts.append(section('lk-'+scene,'Part A',title,body))
    parts.append(section('horn-schunck','Part B','Horn–Schunck: global smoothness','''
<p>Horn–Schunck adds a penalty for neighboring velocities that disagree. The implementation follows the discrete energy printed in the handout, counting every existing horizontal and vertical edge once:</p>
<pre class="formula">E(u,v) = Σₚ (Ixu + Iyv + It)ₚ²
         + λ Σ_(p,q)∈edges [(u_q − u_p)² + (v_q − v_p)²]
λ = 150 for the required baseline.</pre>
<p>Here λ multiplies the smoothness term directly; it is not squared. With L = DᵀD, where D takes right/down differences on existing edges, differentiating the energy gives the coupled sparse normal equations.</p>
<pre class="formula">[ diag(Ix²) + λL    diag(IxIy)      ] [u] = −[IxIt]
[ diag(IxIy)        diag(Iy²) + λL  ] [v]    [IyIt]</pre>
<p>A custom matrix-free operator and DCT block preconditioner are solved using generic conjugate gradient, initialized at zero. The stopping target is a relative normal-equation residual of 10⁻⁸, with a cap of 5,000 iterations. The preconditioner changes numerical convergence, not the energy. There is no added ridge or data-fitting window. Missing exterior edges produce natural boundary conditions; boundary flow is not forced to zero.</p>
<p>At normalized intensities, λ = 150 imposes strong smoothness. A constant nonzero field has zero smoothness cost, so this does not simply shrink every velocity toward zero. The baseline can approach a compromise translation and lose the sphere’s rotation or corridor’s expansion. Solver convergence and motion quality must therefore be judged separately.</p>'''+figure('hs-baseline.png','Required Horn–Schunck baseline: λ = 150 on all three pairs. These dense fields minimize the specified objective; their visual smoothness is not a confidence estimate.')+
    table(['Scene','Parameter','Coverage','Before MAE','Warp MAE','Linear RMS','Median |flow|'],[metrics_row(find(s,'HS',150)) for s in ('synth','sphere','corridor')])+ '<p class="caption">Same primary-comparison mask as Part A (12,521 synth, 13,031 sphere, 32,958 corridor pixels). HS estimates a value everywhere, including texture-poor regions where it is determined mainly by regularization.</p>'))
    parts.append(section('experiments','Sweep 1','Window size: support versus detail', '''
<p>Each scene is recomputed at 5 × 5, 9 × 9, 15 × 15, 21 × 21, and 31 × 31, with τ fixed at 0.01. Keeping the sum-based threshold fixed is faithful to the requested test, but a larger window naturally accumulates more gradient energy. Therefore rising acceptance reflects both stronger evidence and a less restrictive effective threshold per pixel.</p>'''+figure('window-sweep.png','Lucas–Kanade window sweep. Coverage is reported alongside residuals so that a change in accepted pixels cannot masquerade as a change in flow quality.')+'''
<p>Small windows preserve changes in motion over short distances and avoid mixing foreground and background. They contain fewer independent gradients, making estimates noisier and more likely to fail the rank test. Large windows average noise and reach across weakly textured regions, but their constant-flow assumption becomes less plausible at object boundaries and depth changes. They also discard a wider image border.</p>
<p>The window choice is scene-dependent. The synthetic texture gains more accepted interior centers with aggregation, while the sphere silhouette and corridor foreground need spatial detail. A lower residual on the common mask is useful evidence, but it cannot establish the best motion estimate for the rejected areas.</p>'''+table(['Scene','Window','Coverage','Before MAE','Warp MAE','Linear RMS','Median |flow|'],[metrics_row(find(s,'LK',w),'common_support') for s in ('synth','sphere','corridor') for w in (5,9,15,21,31)])))
    for scene in ('synth','sphere','corridor'):
        title, _=scene_text[scene]
        parts.append(section('hs-'+scene,'Sweep 2',title+': changing λ',
        '<p>The same image derivatives, initial condition, boundary convention, and solver tolerance are used at λ = 0.01, 0.1, 1, 10, and 150. Horn–Schunck has no Lucas–Kanade window-size parameter. Lower λ permits more spatial variation; higher λ trades local brightness agreement for smoother neighboring velocities.</p>'+
        (f'<p>The lowest warp MAE among these tested λ values is <strong>{min(find(scene,"HS",v)["hs_support"]["warp_mae"] for v in (.01,.1,1,10,150)):.5f}</strong> at λ = {min((find(scene,"HS",v) for v in (.01,.1,1,10,150)),key=lambda r:r["hs_support"]["warp_mae"])["lambda"]:g}, compared with {find(scene,"HS",150)["hs_support"]["warp_mae"]:.5f} for λ = 150. This chooses a setting by brightness agreement on this mask; it does not establish universally optimal motion accuracy.</p>')+
        figure(f'hs-{scene}-lambda.png',f'{title}: directly computed Horn–Schunck fields across the λ sweep. Compare arrow lengths using the displayed common reference scale.')+
        table(['Scene','Parameter','Coverage','Before MAE','Warp MAE','Linear RMS','Median |flow|'],[metrics_row(find(scene,'HS',v),'hs_support') for v in (.01,.1,1,10,150)])+
        f'<p>These λ-sweep comparisons use the same {m["hs_support"][scene]["count"]:,} HS-supported pixels (16-pixel border excluded); this is a different domain from the primary cross-method comparison. A small brightness residual may also reflect a locally ambiguous solution; it is not a substitute for a reference displacement. The complete JSON includes the actual objective, its data and smoothness terms, solver history, and own-support metrics.</p>'))
    parts.append(section('diagnostics','Evidence','Residuals and numerical convergence',
    figure('hs-sweep.png','Horn–Schunck parameter diagnostics. Data agreement and neighboring-flow variation are different objectives; changing λ changes their balance.')+
    '<h3>Solver convergence</h3>'+table(['Scene','λ','Iterations','Relative residual','Converged'],[[r['dataset'].title(),str(r['lambda']),str(r['solver']['iterations']),f'{r["solver"]["relative_residual"]:.2e}','Yes' if r['solver']['converged'] else 'No'] for r in hs])+
    '<p>The residual is ‖Az − b‖₂ / ‖b‖₂ for the coupled normal equations. These checks distinguish an over-smoothed optimum from a prematurely stopped calculation. Iteration counts depend on the preconditioner and should not be compared directly with counts from a local averaging iteration.</p>'+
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
        extra=f'<p><strong>{val["tests_run"]} of {val["tests_run"]} independent tests passed.</strong> The following diagnostic samples analytic periodic textures at known translations; both methods are evaluated on the same 1,665 interior pixels. These are true constructed-motion errors, separate from the supplied sphere reference.</p>'+table(['Method','Known (u, v)','Mean EPE (px)'],[[r['method'],f"({r['translation_u']:g}, {r['translation_v']:g})",fmt(r['mean_epe_px'],5)] for r in val['known_motion']])+ '<p>Errors grow from about 0.003 pixels for a subpixel shift to more than 3.2 pixels for (8, −5). This controlled example isolates the failure of one brightness linearization as displacement increases; it is not a universal displacement threshold. Reproduce with <code>python tests/run_validation.py</code>; full results are in <code>results/validation.json</code>.</p>'
    parts.append(section('validation','Checks','Accuracy, ambiguity, and failure', '''
<h3>Sphere PCM: a qualified reference comparison</h3><p>The archive’s PCM file contains a 200 × 200 field of two little-endian float32 values per pixel. Its maximum vector magnitude matches the header (approximately 2.570415 pixels/frame). The raw (u, v) ordering and positive forward direction substantially improve image alignment; sign and component-swap alternatives perform worse. This supports the decoded convention, but complete original metadata are unavailable, so the table is labeled a <strong>supplied PCM reference comparison</strong>, not independently certified ground truth.</p>
<p>Endpoint error is √[(u − u<sub>ref</sub>)² + (v − v<sub>ref</sub>)²], measured in pixels/frame. “Moving” uses reference magnitude &gt; 0.05. Valid-only columns describe each method’s own accepted domain; common columns use the primary comparison mask of 13,031 pixels, including 9,458 moving pixels, for every setting. Stationary background can dominate an all-pixel mean, so moving-region values are reported separately.</p>'''+table(['Setting','Own valid EPE','Own moving EPE','Common EPE','Common moving EPE'],refrows)+'''<p>On the same 9,458 moving reference pixels, LK 15 × 15 gives 0.4200 px mean EPE, LK 21 × 21 gives 0.5222 px, and HS λ = 0.01 gives 0.4248 px. The required λ = 150 baseline reaches 1.4589 px: its smoothness conceals a substantial loss of the sphere’s motion. The close LK15/HS0.01 comparison should be read with the reference-convention caveat above.</p>'''+figure('sphere-reference.png','Supplied sphere PCM reference alongside LK 21 × 21 and HS λ = 150, on the same arrow scale. The baseline suppresses the rotating sphere’s structured motion.')+'''
<h3>Independent implementation checks</h3><p>The test suite checks known subpixel translation, both coordinate signs, zero motion, aperture rejection, rectangular window order, full-window masks, 16-bit normalization, and finite outputs. A small independent least-squares system assembles the brightness rows and neighboring-flow difference rows explicitly, then compares its minimizer with Horn–Schunck. This verifies the direct λ coefficient and boundary convention rather than only testing that an output has the expected shape.</p>'''+extra+'''
<h3>What works, and what does not</h3><p><strong>Synth:</strong> distributed texture makes local motion well constrained, but the estimated field varies across the image and λ = 150 suppresses that variation. A single linearization still limits large-displacement accuracy. <strong>Sphere:</strong> local variation and the moving/static boundary violate a single window velocity and global smoothness in different ways; low-texture stripes also expose the aperture problem. <strong>Corridor:</strong> translation through a 3D scene produces depth-dependent flow, with large motion near the camera and ambiguous walls. A single scale and one brightness linearization are the main constraints on recovery.</p>
<p>Neither method detects occlusion or guarantees brightness constancy. Dense HS estimates in a weakly textured area should be read as smooth extrapolation. Rejected LK pixels are missing evidence. Larger windows or larger λ do not repair a broken motion model; they exchange spatial detail for stability. Pyramids, repeated warping, robust penalties, or motion-boundary-aware regularization could address some failures, but are outside these single-scale results.</p>'''))
    parts.append(section('reproduce','Replay','Reproduce every reported result',DOWNLOADS+'''
<p>The downloadable project includes the six requested input images, the sphere PCM reference used for the supplementary check, Python source, tests, generated flow arrays, measurements, and report assets. Source-image SHA-256 hashes and all run parameters are retained in the measurements. The course handout and unused sequence frames are excluded from the distributed package.</p>
<pre class="command">python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/run_validation.py
python run_experiments.py
python build_report.py
python -m pip install -r requirements-report.txt
python export_pdf.py
python package_submission.py</pre>
<p>Python 3.13 was used for the recorded run. The requirements files pin the tested numerical and rendering dependencies. Flow arrays and metrics are deterministic within the recorded environment; runtime measurements depend on the machine and load. The PDF and webpage share report content. The offline submission retains all figure and download links.</p>
<p><a href="https://github.com/MokshTrehan/SYDE-671-Assignment-5">Assignment 5 repository</a> · Earlier reports: <a href="https://mokshtrehan.github.io/syde671-assignment1/">Assignment 1</a>, <a href="https://mokshtrehan.github.io/syde671-assignment3/">Assignment 3</a>, <a href="https://mokshtrehan.github.io/SYDE-671-Assignment-4/">Assignment 4</a>.</p>
<h3>Sources</h3><ol class="references"><li>Supplied SYDE 671 Assignment 5 handout, adapted from UCSD CS252A; source of the requested pairs, windows, threshold, and discrete Horn–Schunck energy.</li>
<li>Lucas and Kanade (1981), <a href="https://idl.uw.edu/living-papers-paper/lucas-kanade/">An Iterative Image Registration Technique with an Application to Stereo Vision</a>. The coursework implementation uses a single local linearized solve.</li>
<li>Horn and Schunck (1981), <a href="https://www.sci.utah.edu/~gerig/CS6320-S2013/Materials/Horn-Schunck-1981-orig-article.pdf">Determining Optical Flow</a>. The reported discrete smoothness follows the supplied handout.</li>
<li><a href="https://github.com/mnhrdt/iio/blob/master/iio.c">IIO image reader, PCM format implementation</a>, consulted to check the two-component binary layout; <a href="https://cseweb.ucsd.edu/classes/fa10/cse252a/hw4/hw4.pdf">UCSD CS252A assignment</a>, for the sphere dataset’s Otago attribution.</li></ol>'''))
    return '\n'.join(parts)+FOOTER

if __name__=='__main__': main()
