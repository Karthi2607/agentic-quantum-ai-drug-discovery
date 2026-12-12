/**
 * QuantumField3D.jsx
 * Ambient full-viewport WebGL background: a rotating 3D lattice of nodes and
 * entangled edges — visually standing in for the molecular graph / qubit
 * network at the heart of the platform. Pure presentation layer (no API
 * calls, no state the rest of the app depends on) — safe to mount anywhere.
 *
 * Replaces the old flat 2D <ParticleCanvas/> with a real depth-aware WebGL
 * scene: slow auto-rotation + subtle mouse parallax. Respects
 * prefers-reduced-motion by freezing rotation. Fails silently (renders
 * nothing) if WebGL is unavailable, so it can never break the app shell.
 */
import { useEffect, useRef } from "react";
import * as THREE from "three";

const NODE_COUNT = 140;
const FIELD_RADIUS = 9;
const LINK_DISTANCE = 2.6;
const COLOR_A = new THREE.Color("#00E5FF"); // cyan — knowledge/data nodes
const COLOR_B = new THREE.Color("#8B5CF6"); // violet — quantum nodes

export default function QuantumField3D({ intensity = 1 }) {
  const mountRef = useRef(null);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
    } catch {
      return; // no WebGL — silently skip, background stays flat colour
    }

    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.set(0, 0, 14);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    mount.appendChild(renderer.domElement);

    // ── Nodes ────────────────────────────────────────────────────────────
    const positions = [];
    const colors = [];
    const pts = [];
    for (let i = 0; i < NODE_COUNT; i++) {
      // distribute inside a sphere, denser toward the shell (feels like an
      // orbital cloud rather than a uniform blob)
      const r = FIELD_RADIUS * Math.cbrt(0.35 + 0.65 * Math.random());
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const x = r * Math.sin(phi) * Math.cos(theta);
      const y = r * Math.sin(phi) * Math.sin(theta);
      const z = r * Math.cos(phi);
      pts.push(new THREE.Vector3(x, y, z));
      positions.push(x, y, z);
      const c = COLOR_A.clone().lerp(COLOR_B, Math.random());
      colors.push(c.r, c.g, c.b);
    }

    const nodeGeo = new THREE.BufferGeometry();
    nodeGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    nodeGeo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    const nodeMat = new THREE.PointsMaterial({
      size: 0.11,
      vertexColors: true,
      transparent: true,
      opacity: 0.85 * intensity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    const points = new THREE.Points(nodeGeo, nodeMat);

    // ── Edges between nearby nodes (entanglement / bond lattice) ──────────
    const linePositions = [];
    const lineColors = [];
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const d = pts[i].distanceTo(pts[j]);
        if (d < LINK_DISTANCE) {
          linePositions.push(pts[i].x, pts[i].y, pts[i].z, pts[j].x, pts[j].y, pts[j].z);
          const fade = 1 - d / LINK_DISTANCE;
          const c = COLOR_A.clone().lerp(COLOR_B, 0.5);
          lineColors.push(c.r, c.g, c.b, fade, c.r, c.g, c.b, fade);
        }
      }
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(linePositions, 3));
    const lineMat = new THREE.LineBasicMaterial({
      color: new THREE.Color("#3fd0ff"),
      transparent: true,
      opacity: 0.14 * intensity,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const lines = new THREE.LineSegments(lineGeo, lineMat);

    const group = new THREE.Group();
    group.add(lines);
    group.add(points);
    group.rotation.x = 0.3;
    scene.add(group);

    // ── Interaction: gentle mouse parallax ─────────────────────────────────
    const pointer = { x: 0, y: 0 };
    const onPointerMove = (e) => {
      pointer.x = (e.clientX / window.innerWidth - 0.5) * 2;
      pointer.y = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    const onResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };
    window.addEventListener("resize", onResize);

    let raf;
    let t = 0;
    const animate = () => {
      raf = requestAnimationFrame(animate);
      if (!reduceMotion) {
        t += 0.0016;
        group.rotation.y = t;
        group.rotation.x = 0.3 + Math.sin(t * 0.6) * 0.08;
      }
      // camera parallax always applies (cheap, and helps depth read even
      // with reduced motion since it's user-driven, not autoplay)
      camera.position.x += (pointer.x * 1.6 - camera.position.x) * 0.02;
      camera.position.y += (-pointer.y * 1.0 - camera.position.y) * 0.02;
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", onResize);
      nodeGeo.dispose();
      nodeMat.dispose();
      lineGeo.dispose();
      lineMat.dispose();
      renderer.dispose();
      if (mount.contains(renderer.domElement)) mount.removeChild(renderer.domElement);
    };
  }, [intensity]);

  return (
    <div
      ref={mountRef}
      aria-hidden="true"
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 0,
        pointerEvents: "none",
        // soft vignette so the lattice recedes behind content instead of
        // competing with it — matches the cinematic, content-first feel
        maskImage: "radial-gradient(ellipse at 50% 40%, black 0%, black 55%, transparent 92%)",
        WebkitMaskImage: "radial-gradient(ellipse at 50% 40%, black 0%, black 55%, transparent 92%)",
      }}
    />
  );
}
