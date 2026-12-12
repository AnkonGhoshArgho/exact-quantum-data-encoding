import csv
import math


def label(value):
    return f'{value:,}'.replace(',', r'\,')


def resource(figure):
    x, width = figure['x'], figure['width']
    positions = figure['row_positions']
    axis = min(positions) - .3
    lines = [r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small]',
             f'\\node[font=\\small\\bfseries] at ({x+width/2:.3f},.55) {{{figure["title"]}}};']
    if figure.get('series'):
        for i in range(4):
            lines.append(f'\\node[anchor=east] at (3.75,{-.95*i-.25:.3f}) {{Block {i+1}}};')
    else:
        for name, y in zip(figure['labels'], positions):
            lines.append(f'\\node[anchor=east] at (3.75,{y:.3f}) {{{name}}};')
    lines.append(f'\\draw[black!65] ({x},{axis:.3f}) -- ({x+width},{axis:.3f});')
    lines.append(f'\\draw[black!35] ({x},.16) -- ({x},{axis:.3f});')
    for tick in figure['ticks']:
        at = x + tick * width / figure['maximum']
        lines.append(f'\\draw ({at:.6f},{axis:.3f}) -- ({at:.6f},{axis-.08:.3f});')
        lines.append(f'\\node[anchor=north,font=\\scriptsize] at ({at:.6f},{axis-.09:.3f}) {{{label(tick)}}};')
    for value, y, color in zip(figure['values'], positions, figure['colors']):
        right = x + value * width / figure['maximum']
        lines.append(f'\\filldraw[draw=black!75,fill={color},line width=.35pt] ({x:.6f},{y-.085:.3f}) rectangle ({right:.6f},{y+.085:.3f});')
        lines.append(f'\\node[anchor=west,font=\\scriptsize] at ({x+width+.1:.3f},{y:.3f}) {{{label(value)}}};')
    if figure.get('series'):
        for at, name, color in [(3.0, 'RAW', 'black!55'), (10.8, 'Prefix encoding', 'white')]:
            y = axis - .65
            lines.append(f'\\filldraw[fill={color},draw=black!75] ({at},{y-.09:.3f}) rectangle ({at+.25},{y+.09:.3f});')
            lines.append(f'\\node[anchor=west] at ({at+.35},{y:.3f}) {{{name}}};')
    return '\n'.join(lines + [r'\end{tikzpicture}']) + '\n'


def correctness(figure):
    basis, error = figure['basis_checks'], figure['phase_error']
    def error_x(value):
        return error['x'] + error['width'] * math.log10(value / error['minimum']) / math.log10(error['maximum'] / error['minimum'])
    lines = [r'\begin{tikzpicture}[x=1cm,y=1cm,font=\small]',
             r'\path[use as bounding box] (0,-1.9) rectangle (16.4,.9);',
             r'\node[font=\small\bfseries] at (4.65,.65) {(a) Basis-input checks};',
             r'\node[font=\small\bfseries] at (12.8,.65) {(b) Amplitude error (log scale)};']
    for i, (name, value) in enumerate(zip(basis['labels'], basis['values'])):
        y = -.34 * i
        right = basis['x'] + value * basis['width'] / basis['maximum']
        lines += [f'\\node[anchor=east] at (3.05,{y:.3f}) {{{name}}};',
                  f'\\filldraw[draw=black!75,fill=black!55,line width=.35pt] ({basis["x"]:.6f},{y-.09:.3f}) rectangle ({right:.6f},{y+.09:.3f});',
                  f'\\node[anchor=west,font=\\scriptsize] at (7.48,{y:.3f}) {{{label(value)}}};']
    lines += [r'\draw[black!35] (3.2,.14) -- (3.2,-1.35);',
              r'\draw[black!65] (3.2,-1.35) -- (7.3,-1.35);']
    for tick in basis['ticks']:
        at = basis['x'] + tick * basis['width'] / basis['maximum']
        text = '0' if tick == 0 else f'{tick/1000000:g} million'
        lines += [f'\\draw ({at:.6f},-1.35) -- ({at:.6f},-1.42);',
                  f'\\node[anchor=north,font=\\scriptsize] at ({at:.6f},-1.46) {{{text}}};']
    lines.append(r'\draw[black!65] (10.25,-1.35) -- (15.35,-1.35);')
    for tick in error['ticks']:
        power = round(math.log10(tick))
        at = error_x(tick)
        lines += [f'\\draw ({at:.6f},-1.35) -- ({at:.6f},-1.42);',
                  f'\\node[anchor=north,font=\\scriptsize] at ({at:.6f},-1.46) {{$10^{{{power}}}$}};']
    at, limit = error_x(error['measured_error']), error_x(error['tolerance'])
    exponent = math.floor(math.log10(error['measured_error']))
    mantissa = error['measured_error'] / 10 ** exponent
    tolerance_power = round(math.log10(error['tolerance']))
    lines += [f'\\fill[black] ({at:.6f},-0.8) circle (.065);',
              f'\\draw[black!65,dotted] ({at:.6f},-0.8) -- ({at:.6f},-1.35);',
              f'\\node[anchor=north,align=center,font=\\scriptsize] at ({at:.6f},.12) {{Largest error\\\\${mantissa:.2f}\\times10^{{{exponent}}}$}};',
              f'\\draw[black,dashed] ({limit:.6f},-.55) -- ({limit:.6f},-1.35);',
              f'\\node[anchor=north,align=center,font=\\scriptsize] at ({limit:.6f},.12) {{Tolerance\\\\$10^{{{tolerance_power}}}$}};']
    return '\n'.join(lines + [r'\end{tikzpicture}']) + '\n'


def export(figures, destination):
    target = destination / 'figures'
    target.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        text = correctness(figure) if name == 'correctness_checks' else resource(figure)
        (target / (name + '.tex')).write_text(text)
        with (target / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.writer(stream)
            if name == 'correctness_checks':
                writer.writerow(['measure', 'value', 'unit'])
                writer.writerows((name, value, 'basis inputs') for name, value in zip(figure['basis_checks']['labels'], figure['basis_checks']['values']))
                writer.writerow(['maximum amplitude error', figure['phase_error']['measured_error'], 'absolute error'])
                writer.writerow(['amplitude tolerance', figure['phase_error']['tolerance'], 'absolute error'])
            else:
                writer.writerow(['configuration', 'value', 'unit'])
                unit = 'gates' if name.endswith('gates') else 'qubits'
                writer.writerows((name, value, unit) for name, value in zip(figure['labels'], figure['values']))
