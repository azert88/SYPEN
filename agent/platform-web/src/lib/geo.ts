// Tunisia drawn from public/tunisia.geojson (Natural Earth 1:50m, public domain, simplified; see public/tunisia.SOURCE.txt).
// Map units: ~10 per degree of latitude; the camera works in these.
export const K = 10, COS = 0.83;
export const project = (lon: number, lat: number): [number, number] => [(lon - 9.5) * K * COS, (lat - 34) * K];

// Real places (geography, not data): where the labels stand.
export const CITIES: { name: string; lon: number; lat: number }[] = [
  { name: "Tunis", lon: 10.18, lat: 36.81 }, { name: "Bizerte", lon: 9.87, lat: 37.27 }, { name: "Sousse", lon: 10.64, lat: 35.83 },
  { name: "Kairouan", lon: 10.1, lat: 35.68 }, { name: "Sfax", lon: 10.76, lat: 34.74 }, { name: "Gabes", lon: 10.1, lat: 33.88 },
  { name: "Djerba", lon: 10.86, lat: 33.81 }, { name: "Gafsa", lon: 8.78, lat: 34.43 }, { name: "Kasserine", lon: 8.83, lat: 35.17 },
  { name: "Tozeur", lon: 8.13, lat: 33.92 },
];
export const TUNIS = project(10.18, 36.81);
export const CENTRE = project(9.5, 33.9);

// The 24 governorates, as places only: the seat of each (public coordinates, rounded to 0.01 degree). There is no boundary
// file here: the cells below are the area closest to each seat (a Voronoi diagram) cut to the country outline, so they
// are approximate and the screen says so.
export type Gov = { name: string; lon: number; lat: number };
export const GOVERNORATES: Gov[] = [
  { name: "Tunis", lon: 10.18, lat: 36.81 }, { name: "Ariana", lon: 10.2, lat: 36.86 }, { name: "Ben Arous", lon: 10.22, lat: 36.75 },
  { name: "Manouba", lon: 10.09, lat: 36.81 }, { name: "Nabeul", lon: 10.74, lat: 36.45 }, { name: "Zaghouan", lon: 10.14, lat: 36.4 },
  { name: "Bizerte", lon: 9.87, lat: 37.27 }, { name: "Beja", lon: 9.18, lat: 36.73 }, { name: "Jendouba", lon: 8.78, lat: 36.5 },
  { name: "Le Kef", lon: 8.71, lat: 36.18 }, { name: "Siliana", lon: 9.37, lat: 36.09 }, { name: "Sousse", lon: 10.64, lat: 35.83 },
  { name: "Monastir", lon: 10.83, lat: 35.78 }, { name: "Mahdia", lon: 11.06, lat: 35.5 }, { name: "Sfax", lon: 10.76, lat: 34.74 },
  { name: "Kairouan", lon: 10.1, lat: 35.68 }, { name: "Kasserine", lon: 8.84, lat: 35.17 }, { name: "Sidi Bouzid", lon: 9.48, lat: 35.04 },
  { name: "Gabes", lon: 10.1, lat: 33.88 }, { name: "Medenine", lon: 10.5, lat: 33.35 }, { name: "Tataouine", lon: 10.45, lat: 32.93 },
  { name: "Gafsa", lon: 8.78, lat: 34.43 }, { name: "Tozeur", lon: 8.13, lat: 33.92 }, { name: "Kebili", lon: 8.97, lat: 33.7 },
];
/** The governorate that holds the feeder FDR-1: the one whose seat is nearest to where the neighbourhood is placed. */
export const FEEDER_GOV = GOVERNORATES.reduce((a, g) => {
  const d = (x: Gov) => Math.hypot(...[project(x.lon, x.lat)[0] - TUNIS[0], project(x.lon, x.lat)[1] - TUNIS[1]] as [number, number]);
  return d(g) < d(a) ? g : a;
});

export type Pt = [number, number];
const area2 = (p: Pt[]) => p.reduce((s, a, i) => { const b = p[(i + 1) % p.length]; return s + a[0] * b[1] - b[0] * a[1]; }, 0);
export const polygonArea = (p: Pt[]) => Math.abs(area2(p)) / 2;

/** Sutherland-Hodgman against one half-plane (keeps the points where `inside` >= 0). */
function clipBy(poly: Pt[], inside: (p: Pt) => number): Pt[] {
  const out: Pt[] = [];
  poly.forEach((a, i) => {
    const b = poly[(i + 1) % poly.length], da = inside(a), db = inside(b);
    if (da >= 0) out.push(a);
    if ((da >= 0) !== (db >= 0)) { const t = da / (da - db); out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]); }
  });
  return out;
}

/** The cell of every seat: the box cut by the bisector with each other seat (counter-clockwise, convex). */
export function voronoiCells(seats: Pt[], box: [number, number, number, number]): Pt[][] {
  const [x0, y0, x1, y1] = box;
  return seats.map((s, i) => {
    let cell: Pt[] = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    seats.forEach((o, j) => {
      if (j === i || !cell.length) return;
      const n: Pt = [o[0] - s[0], o[1] - s[1]], c = n[0] * (s[0] + o[0]) / 2 + n[1] * (s[1] + o[1]) / 2;
      cell = clipBy(cell, (p) => c - (n[0] * p[0] + n[1] * p[1]));
    });
    return cell;
  });
}

/** `subject` (any simple polygon) cut to the convex counter-clockwise `clip`. */
export function clipToConvex(subject: Pt[], clip: Pt[]): Pt[] {
  let out = subject;
  clip.forEach((a, i) => {
    if (!out.length) return;
    const b = clip[(i + 1) % clip.length];
    out = clipBy(out, (p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]));
  });
  return out;
}

/** The approximate governorate areas: each cell cut to the country's rings (projected map units). */
export function govAreas(rings: Pt[][]): { gov: Gov; polys: Pt[][] }[] {
  const all = rings.flat();
  const box: [number, number, number, number] = [Math.min(...all.map((p) => p[0])) - 1, Math.min(...all.map((p) => p[1])) - 1,
    Math.max(...all.map((p) => p[0])) + 1, Math.max(...all.map((p) => p[1])) + 1];
  const cells = voronoiCells(GOVERNORATES.map((g) => project(g.lon, g.lat)), box);
  return GOVERNORATES.map((gov, i) => ({ gov, polys: rings.map((r) => clipToConvex(r, cells[i])).filter((p) => p.length >= 3 && polygonArea(p) > 1e-4) }));
}
