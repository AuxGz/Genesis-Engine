//! Deterministic orthographic camera transforms and entity picking.
use crate::snapshot::Snapshot;
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub center_m: [f64; 2],
    pub pixels_per_meter: f64,
}
impl Camera {
    pub fn new(center_m: [f64; 2], pixels_per_meter: f64) -> Option<Self> {
        let c = Self {
            center_m,
            pixels_per_meter,
        };
        c.valid().then_some(c)
    }
    fn valid(self) -> bool {
        self.center_m.iter().all(|v| v.is_finite())
            && self.pixels_per_meter.is_finite()
            && self.pixels_per_meter > 0.0
    }
    pub fn world_to_screen(self, w: [f64; 2], v: [f64; 2]) -> Option<[f64; 2]> {
        if !self.valid()
            || w.iter().chain(v.iter()).any(|x| !x.is_finite())
            || v.iter().any(|x| *x <= 0.0)
        {
            return None;
        }
        Some([
            v[0] / 2.0 + (w[0] - self.center_m[0]) * self.pixels_per_meter,
            v[1] / 2.0 - (w[1] - self.center_m[1]) * self.pixels_per_meter,
        ])
    }
    pub fn screen_to_world(self, s: [f64; 2], v: [f64; 2]) -> Option<[f64; 2]> {
        if !self.valid()
            || s.iter().chain(v.iter()).any(|x| !x.is_finite())
            || v.iter().any(|x| *x <= 0.0)
        {
            return None;
        }
        Some([
            self.center_m[0] + (s[0] - v[0] / 2.0) / self.pixels_per_meter,
            self.center_m[1] - (s[1] - v[1] / 2.0) / self.pixels_per_meter,
        ])
    }
    pub fn pan_pixels(&mut self, dx: f64, dy: f64) -> bool {
        if !self.valid() || !dx.is_finite() || !dy.is_finite() {
            return false;
        }
        self.center_m[0] -= dx / self.pixels_per_meter;
        self.center_m[1] += dy / self.pixels_per_meter;
        true
    }
    pub fn zoom_at(&mut self, f: f64, s: [f64; 2], v: [f64; 2]) -> bool {
        let Some(a) = self.screen_to_world(s, v) else {
            return false;
        };
        if !f.is_finite() || f <= 0.0 {
            return false;
        }
        let z = (self.pixels_per_meter * f).clamp(1e-6, 1e9);
        self.pixels_per_meter = z;
        self.center_m = [
            a[0] - (s[0] - v[0] / 2.0) / z,
            a[1] + (s[1] - v[1] / 2.0) / z,
        ];
        true
    }
}
pub fn pick_entity(s: &Snapshot, c: Camera, v: [f64; 2], p: [f64; 2]) -> Option<String> {
    let mut best: Option<(f64, &str)> = None;
    for e in &s.particles {
        let q = c.world_to_screen([e.position_m[0], e.position_m[1]], v)?;
        let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
        if d <= (e.radius_m * c.pixels_per_meter).powi(2)
            && best.map_or(true, |(bd, id)| d < bd || (d == bd && e.id.as_str() < id))
        {
            best = Some((d, &e.id));
        }
    }
    best.map(|(_, id)| id.to_owned())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::parse_snapshot;
    #[test]
    fn transform_pan_and_anchor_zoom() {
        let mut c = Camera::new([3., -2.], 10.).unwrap();
        let v = [800., 600.];
        let w = [8., 4.];
        assert_eq!(
            c.screen_to_world(c.world_to_screen(w, v).unwrap(), v)
                .unwrap(),
            w
        );
        let s = [600., 100.];
        let a = c.screen_to_world(s, v).unwrap();
        assert!(c.zoom_at(2., s, v));
        assert_eq!(c.screen_to_world(s, v).unwrap(), a);
        assert!(c.pan_pixels(20., -10.));
        assert_eq!(c.world_to_screen(a, v).unwrap(), [620., 90.]);
    }
    #[test]
    fn picks_nearest_and_stable_id_tie() {
        let s=parse_snapshot(br#"{"tick":"1","revision":0,"selection":null,"truncated":false,"particles":[{"id":"z","position_m":[0,0,0],"radius_m":1},{"id":"a","position_m":[0,0,0],"radius_m":1}]}"#).unwrap();
        let c = Camera::new([0., 0.], 10.).unwrap();
        assert_eq!(
            pick_entity(&s, c, [100., 100.], [50., 50.]).as_deref(),
            Some("a")
        );
        assert_eq!(pick_entity(&s, c, [100., 100.], [70.1, 50.]), None);
    }
}
