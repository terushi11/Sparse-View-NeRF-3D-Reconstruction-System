import React, { useEffect, useMemo, useRef, useState, useCallback } from "react";
import { Canvas, useFrame, invalidate } from "@react-three/fiber";
import { OrbitControls, useGLTF, Html } from "@react-three/drei";
import * as THREE from "three";

// ---------- UV -> 3D mapping helpers ----------
function pointInTri2D(p, a, b, c) {
  const v0 = new THREE.Vector2().subVectors(c, a);
  const v1 = new THREE.Vector2().subVectors(b, a);
  const v2 = new THREE.Vector2().subVectors(p, a);

  const dot00 = v0.dot(v0);
  const dot01 = v0.dot(v1);
  const dot02 = v0.dot(v2);
  const dot11 = v1.dot(v1);
  const dot12 = v1.dot(v2);

  const denom = dot00 * dot11 - dot01 * dot01;
  if (Math.abs(denom) < 1e-12) return null;

  const invDen = 1 / denom;
  const u = (dot11 * dot02 - dot01 * dot12) * invDen;
  const v = (dot00 * dot12 - dot01 * dot02) * invDen;

  if (u >= 0 && v >= 0 && u + v <= 1) {
    return { wa: 1 - u - v, wb: v, wc: u };
  }
  return null;
}

// ---------- FAST UV Grid Index ----------
class UVGridIndex {
  constructor(mesh, gridSize = 256) {
    this.mesh = mesh;
    this.gridSize = gridSize;
    this.cells = new Map();
    this.tris = [];
    this._build();
  }

  _key(gx, gy) {
    return (gx << 16) ^ gy;
  }

  _clamp01(x) {
    return Math.max(0, Math.min(1, x));
  }

  _insertTri(triIdx, umin, vmin, umax, vmax) {
    const gs = this.gridSize;

    const x0 = Math.floor(this._clamp01(umin) * (gs - 1));
    const y0 = Math.floor(this._clamp01(vmin) * (gs - 1));
    const x1 = Math.floor(this._clamp01(umax) * (gs - 1));
    const y1 = Math.floor(this._clamp01(vmax) * (gs - 1));

    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const k = this._key(x, y);
        let arr = this.cells.get(k);
        if (!arr) {
          arr = [];
          this.cells.set(k, arr);
        }
        arr.push(triIdx);
      }
    }
  }

  _build() {
    const mesh = this.mesh;
    const geom = mesh.geometry;
    const posAttr = geom.getAttribute("position");
    const uvAttr = geom.getAttribute("uv");
    const index = geom.getIndex();

    if (!posAttr || !uvAttr) return;

    const triCount = index ? index.count / 3 : posAttr.count / 3;

    for (let t = 0; t < triCount; t++) {
      const i0 = index ? index.getX(t * 3 + 0) : t * 3 + 0;
      const i1 = index ? index.getX(t * 3 + 1) : t * 3 + 1;
      const i2 = index ? index.getX(t * 3 + 2) : t * 3 + 2;

      const uvA = new THREE.Vector2(uvAttr.getX(i0), uvAttr.getY(i0));
      const uvB = new THREE.Vector2(uvAttr.getX(i1), uvAttr.getY(i1));
      const uvC = new THREE.Vector2(uvAttr.getX(i2), uvAttr.getY(i2));

      const umin = Math.min(uvA.x, uvB.x, uvC.x);
      const vmin = Math.min(uvA.y, uvB.y, uvC.y);
      const umax = Math.max(uvA.x, uvB.x, uvC.x);
      const vmax = Math.max(uvA.y, uvB.y, uvC.y);

      const vA = new THREE.Vector3(posAttr.getX(i0), posAttr.getY(i0), posAttr.getZ(i0));
      const vB = new THREE.Vector3(posAttr.getX(i1), posAttr.getY(i1), posAttr.getZ(i1));
      const vC = new THREE.Vector3(posAttr.getX(i2), posAttr.getY(i2), posAttr.getZ(i2));

      const triIdx = this.tris.length;
      this.tris.push({ uvA, uvB, uvC, vA, vB, vC });

      this._insertTri(triIdx, umin, vmin, umax, vmax);
    }
  }

  uvToWorld(u, v) {
    const gs = this.gridSize;
    const gx = Math.floor(this._clamp01(u) * (gs - 1));
    const gy = Math.floor(this._clamp01(v) * (gs - 1));
    const k = this._key(gx, gy);
    const list = this.cells.get(k);

    if (!list || list.length === 0) return null;

    const p = new THREE.Vector2(u, v);

    for (const triIdx of list) {
      const tri = this.tris[triIdx];
      const bary = pointInTri2D(p, tri.uvA, tri.uvB, tri.uvC);
      if (!bary) continue;

      const local = new THREE.Vector3()
        .addScaledVector(tri.vA, bary.wa)
        .addScaledVector(tri.vB, bary.wb)
        .addScaledVector(tri.vC, bary.wc);

      return this.mesh.localToWorld(local);
    }

    return null;
  }
}

// ---------- View mode materials ----------
const MAT_SOLID = new THREE.MeshStandardMaterial({
  color: new THREE.Color(0.75, 0.75, 0.75),
  roughness: 1.0,
  metalness: 0.0,
});

const MAT_WIREFRAME = new THREE.MeshBasicMaterial({
  color: new THREE.Color(1, 1, 1),
  wireframe: true,
});

const CLASSIFICATION_COLORS = {
  Premium: "#FFD700",      // Yellow
  "Grade A": "#00C853",    // Green
  "Grade B": "#2962FF",    // Blue
  Processing: "#AA00FF",   // Violet
  Rejected: "#D50000",     // Red
};

function getClassificationColor(classification) {
  return CLASSIFICATION_COLORS[classification] || "#FFFFFF";
}

function getOrangeAnchor(markers, orangeId, scene, markerPosition, totalOranges = 1) {
  // 1) First try the true defect-marker-based anchor
  if (orangeId && markers?.length) {
    const points = markers.filter((m) => m.orange_id === orangeId);

    if (points.length) {
      let sumX = 0;
      let sumZ = 0;
      let topY = -Infinity;

      for (const p of points) {
        sumX += p.world.x;
        sumZ += p.world.z;
        if (p.world.y > topY) topY = p.world.y;
      }

      const avgX = sumX / points.length;
      const avgZ = sumZ / points.length;

      return new THREE.Vector3(avgX, topY + 0.14, avgZ);
    }
  }

  // 2) Fallback: place label using scene bounds + marker position
  if (!scene) return null;

  const box = new THREE.Box3().setFromObject(scene);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());

  const safeTotal = Math.max(totalOranges, 1);
  const idx = Math.max(0, (markerPosition || 1) - 1);
  const normalized = safeTotal > 1 ? idx / (safeTotal - 1) : 0.5;

  // spread labels more toward the sides instead of crowding the center
  const left = center.x - size.x * 0.32;
  const step = safeTotal > 1 ? (size.x * 0.64) / (safeTotal - 1) : 0;
  let x = left + idx * step;

  // add a small side bias so middle labels don't sit too centered
  const sideBias = (normalized - 0.5) * size.x * 0.18;
  x += sideBias;

  // keep fallback labels a little above the oranges
  const y = center.y + size.y * 0.60;

  // keep them slightly in front
  const z = center.z + size.z * 0.08;

  return new THREE.Vector3(x, y, z);
}

function applyViewMode(scene, mode) {
  if (!scene) return;

  scene.traverse((obj) => {
    if (!obj.isMesh) return;
    if (!obj.userData.__origMaterial) obj.userData.__origMaterial = obj.material;

    let nextMaterial = obj.userData.__origMaterial;

    if (mode === "solid") nextMaterial = MAT_SOLID;
    else if (mode === "wireframe") nextMaterial = MAT_WIREFRAME;

    if (obj.material !== nextMaterial) {
      obj.material = nextMaterial;
      obj.material.needsUpdate = true;
    }
  });
}

// ---------- Scene components ----------
function Model({ url, onMeshesReady, onSceneReady }) {
  const { scene } = useGLTF(url);

  useEffect(() => {
    if (!scene) return;

    onSceneReady(scene);

    const meshes = [];
    scene.traverse((obj) => {
      if (!obj.isMesh) return;
      const geom = obj.geometry;
      const hasUV = !!geom?.getAttribute?.("uv");
      if (hasUV) meshes.push(obj);
    });

    if (meshes.length === 0) {
      scene.traverse((obj) => {
        if (obj.isMesh) meshes.push(obj);
      });
    }

    onMeshesReady(meshes);
  }, [scene, onMeshesReady, onSceneReady]);

  return <primitive object={scene} />;
}

function Markers({ markers, visible, selectedId, onSelect }) {
  const dotGeometry = useMemo(() => new THREE.SphereGeometry(0.008, 8, 8), []);
  const haloGeometry = useMemo(() => new THREE.SphereGeometry(0.012, 8, 8), []);

  const blackMat = useMemo(() => new THREE.MeshBasicMaterial({ color: "#111111" }), []);
  const greenMat = useMemo(() => new THREE.MeshBasicMaterial({ color: "#00c853" }), []);

  const blackHaloMat = useMemo(
  () =>
    new THREE.MeshBasicMaterial({
      color: "#111111",
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    }),
  []
);

const greenHaloMat = useMemo(
  () =>
    new THREE.MeshBasicMaterial({
      color: "#00c853",
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    }),
  []
);

  if (!visible) return null;

  return (
    <>
      {markers.map((m) => {
        const isSelected = selectedId === m.id;

        return (
          <group key={m.id} position={m.world}>
            <mesh
              geometry={dotGeometry}
              material={isSelected ? greenMat : blackMat}
              onClick={(e) => {
                e.stopPropagation();
                onSelect(m.data);
              }}
            />
            <mesh
              geometry={haloGeometry}
              material={isSelected ? greenHaloMat : blackHaloMat}
            />
          </group>
        );
      })}
    </>
  );
}

function ClassificationMarkers({ oranges, markerPoints, selectedOrange, onSelectOrange, scene }) {
  const orangeAnchors = useMemo(() => {
    return oranges
      .map((orange) => {
        const position = getOrangeAnchor(
          markerPoints,
          orange.orange_id,
          scene,
          orange.marker_position,
          oranges.length
        );

        if (!position) return null;

        return {
          ...orange,
          position,
        };
      })
      .filter(Boolean);
  }, [oranges, markerPoints, scene]);

  return (
    <>
      {orangeAnchors.map((orange) => {
        const isSelected = selectedOrange?.orange_id === orange.orange_id;
        const bgColor = getClassificationColor(orange.classification);

        return (
          <group key={orange.orange_id} position={orange.position}>
            <Html
              center
              distanceFactor={1.8}
              sprite
              occlude={false}
            >
              <div
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectOrange(orange);
                }}
                style={{
                  background: bgColor,
                  color: "#000",
                  fontWeight: 700,
                  fontSize: "10px",
                  padding: "3px 7px",
                  borderRadius: "999px",
                  boxShadow: isSelected
                    ? "0 0 0 1.5px rgba(255,255,255,0.75), 0 3px 8px rgba(0,0,0,0.22)"
                    : "0 2px 6px rgba(0,0,0,0.18)",
                  whiteSpace: "nowrap",
                  cursor: "pointer",
                  userSelect: "none",
                  border: "1px solid rgba(0,0,0,0.15)",
                  transform: isSelected ? "scale(0.98)" : "scale(0.95)",
                  transition: "all 0.12s ease",
                }}
              >
                {isSelected ? `${orange.orange_id} • ${orange.classification}` : orange.classification}
              </div>
            </Html>
          </group>
        );
      })}
    </>
  );
}

export default function App() {
  const [glbUrl, setGlbUrl] = useState(null);
  const [defects, setDefects] = useState([]);
  const [oranges, setOranges] = useState([]);
  const [meshes, setMeshes] = useState([]);
  const [scene, setScene] = useState(null);

  const [markersOn, setMarkersOn] = useState(true);
  const [selected, setSelected] = useState(null);
  const [selectedOrange, setSelectedOrange] = useState(null);
  const [viewMode, setViewMode] = useState("materialPreview");
  const [autoLoadStatus, setAutoLoadStatus] = useState("Waiting for manifest...");
  const [showLoadPanel, setShowLoadPanel] = useState(true);

  const glbObjectUrlRef = useRef(null);
  const lastManifestRef = useRef(null);

  const controlsRef = useRef(null);
  const initialCameraRef = useRef({
    position: new THREE.Vector3(1.1, 0.8, 1.1),
    target: new THREE.Vector3(0, 0, 0),
  });

  const uvIndexes = useMemo(() => {
    if (!meshes?.length) return [];
    return meshes.map((m) => new UVGridIndex(m, 128));
  }, [meshes]);

  function resetLoadedScene() {
    setMeshes([]);
    setScene(null);
    setSelected(null);
  }

  function handleGLB(file) {
    if (glbObjectUrlRef.current) {
      URL.revokeObjectURL(glbObjectUrlRef.current);
      glbObjectUrlRef.current = null;
    }

    const url = URL.createObjectURL(file);
    glbObjectUrlRef.current = url;

    setGlbUrl(url);
    resetLoadedScene();
  }

  useEffect(() => {
    if (!scene || !controlsRef.current) return;

    // wait a bit to ensure geometry is ready
    const timeout = setTimeout(() => {
      fitCameraToObject(scene, controlsRef.current);
    }, 100);

    return () => clearTimeout(timeout);
  }, [scene]);

  async function handleJSON(file) {
    const text = await file.text();
    const data = JSON.parse(text);
    const list = Array.isArray(data) ? data : data.defects || [];
    setDefects(list);
    setSelected(null);
  }

  async function handleOrangeJSON(file) {
    const text = await file.text();
    const data = JSON.parse(text);
    const list = Array.isArray(data?.oranges) ? data.oranges : [];
    setOranges(list);
    setSelectedOrange(null);
  }

  // Auto-load from manifest.json
  useEffect(() => {
    let cancelled = false;

    async function loadFromManifest() {
      try {
        const res = await fetch("/manifest.json", { cache: "no-store" });
        if (!res.ok) throw new Error("Manifest not available yet");

        const manifest = await res.json();
        if (cancelled) return;

        const manifestKey = `${manifest.glb}|${manifest.defects}|${manifest.oranges || ""}|${manifest.updated_at || ""}`;
        if (lastManifestRef.current === manifestKey) {
          return;
        }
        lastManifestRef.current = manifestKey;

        if (manifest.glb) {
          if (glbObjectUrlRef.current) {
            URL.revokeObjectURL(glbObjectUrlRef.current);
            glbObjectUrlRef.current = null;
          }
          setGlbUrl(`${manifest.glb}?t=${Date.now()}`);
          resetLoadedScene();
        }

        if (manifest.defects) {
          const defectsRes = await fetch(`${manifest.defects}?t=${Date.now()}`, { cache: "no-store" });
          if (!defectsRes.ok) throw new Error("Could not load defects JSON");

          const json = await defectsRes.json();
          if (cancelled) return;

          const list = Array.isArray(json) ? json : json.defects || [];
          setDefects(list);
          setSelected(null);
        }

        if (manifest.oranges) {
          const orangesRes = await fetch(`${manifest.oranges}?t=${Date.now()}`, { cache: "no-store" });
          if (!orangesRes.ok) throw new Error("Could not load oranges JSON");

          const orangesJson = await orangesRes.json();
          if (cancelled) return;

          const orangeList = Array.isArray(orangesJson?.oranges) ? orangesJson.oranges : [];
          setOranges(orangeList);
          setSelectedOrange(null);
        }

        setAutoLoadStatus(`Auto-loaded: ${manifest.updated_at || "latest batch"}`);
      } catch (err) {
        if (!cancelled) {
          setAutoLoadStatus("Waiting for manifest...");
        }
      }
    }

    loadFromManifest();
    const timer = setInterval(loadFromManifest, 3000);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!scene) return;
    applyViewMode(scene, viewMode);
  }, [scene, viewMode]);

  useEffect(() => {
    return () => {
      if (glbObjectUrlRef.current) {
        URL.revokeObjectURL(glbObjectUrlRef.current);
        glbObjectUrlRef.current = null;
      }
    };
  }, []);

  const handleCreated = useCallback(({ gl }) => {
    gl.outputColorSpace = THREE.SRGBColorSpace;
    gl.toneMapping = THREE.ACESFilmicToneMapping;
    gl.toneMappingExposure = 1.15;
  }, []);

  const defectCount = defects?.length || 0;

  const handleShowAllDefects = () => {
    setSelectedOrange(null);
    setSelected(null);
  };

  const handleResetView = () => {
    const controls = controlsRef.current;
    if (!controls) return;

    const { position, target } = initialCameraRef.current;

    controls.object.position.copy(position);
    controls.target.copy(target);
    controls.update();
  };

  function fitCameraToObject(scene, controls) {
    if (!scene || !controls) return;

    const box = new THREE.Box3().setFromObject(scene);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());

    const maxDim = Math.max(size.x, size.y, size.z);

    // distance formula for perspective camera
    const fov = controls.object.fov * (Math.PI / 180);
    let distance = maxDim / (2 * Math.tan(fov / 2));

    distance *= 1.4; // padding (adjust if needed)

    const direction = new THREE.Vector3(1, 0.8, 1).normalize();

    const newPos = center.clone().add(direction.multiplyScalar(distance));

    controls.object.position.copy(newPos);
    controls.target.copy(center);
    controls.update();

    // save as "original position"
    initialCameraRef.current = {
      position: newPos.clone(),
      target: center.clone(),
    };
  }

  const markerPoints = useMemo(() => {
    if (!uvIndexes?.length || !defects?.length) return [];

    const out = [];

    for (const d of defects) {
      const [W, H] = d.img_size || [1, 1];
      const [cx, cy] = d.centroid_px || d.center_px || [0, 0];

      if (!W || !H) continue;

      const u = cx / W;
      const v = cy / H;

      let world = null;
      for (const idx of uvIndexes) {
        world = idx.uvToWorld(u, v);
        if (world) break;
      }

      if (world) {
        out.push({
          id: d.id,
          world,
          orange_id: d.orange_id || null,
          marker_position: d.marker_position || null,
          data: d,
        });
      }
    }

    return out;
  }, [uvIndexes, defects]);

  const viewerOrangeSummaries = useMemo(() => {
    return oranges.map((orange) => {
      const orangeMarkers = markerPoints.filter((m) => m.orange_id === orange.orange_id);

      return {
        ...orange,
        visible_marker_count: orangeMarkers.length,
        visible_markers: orangeMarkers,
      };
    });
  }, [oranges, markerPoints]);

  const selectedOrangeSummary = selectedOrange
    ? viewerOrangeSummaries.find((o) => o.orange_id === selectedOrange.orange_id) || selectedOrange
    : null;

  const visibleMarkers = selectedOrange
    ? markerPoints.filter((m) => m.orange_id === selectedOrange.orange_id)
    : markerPoints;

  useEffect(() => {
    invalidate();
  }, [
    glbUrl,
    markersOn,
    selected,
    selectedOrange,
    viewMode,
    scene,
    visibleMarkers,
  ]);

  return (
    <div style={{ display: "flex", height: "100vh", width: "100vw" }}>
      <div style={{ flex: 1, position: "relative", minWidth: 0 }}>
        <button
          onClick={() => setShowLoadPanel((v) => !v)}
          style={{
            position: "absolute",
            top: 12,
            left: 12,
            zIndex: 20,
            background: "rgba(0,0,0,0.72)",
            color: "white",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "10px 14px",
            cursor: "pointer",
          }}
        >
          {showLoadPanel ? "Hide Panel" : "Show Panel"}
        </button>

        <button
          onClick={handleResetView}
          style={{
            position: "absolute",
            top: 12,
            right: 12,
            zIndex: 20,
            background: "rgba(0,0,0,0.72)",
            color: "white",
            border: "1px solid rgba(255,255,255,0.14)",
            borderRadius: 10,
            padding: "10px 14px",
            cursor: "pointer",
          }}
        >
          Reset View
        </button>

        {showLoadPanel && (
          <div
            style={{
              position: "absolute",
              top: 58,
              left: 12,
              zIndex: 10,
              background: "rgba(0,0,0,0.65)",
              color: "white",
              padding: 12,
              borderRadius: 10,
              width: 330,
              backdropFilter: "blur(6px)",
            }}
          >
            <div style={{ display: "grid", gap: 10 }}>
              <div style={{ fontSize: 12, opacity: 0.85 }}>{autoLoadStatus}</div>

              <label>
                <div style={{ fontSize: 12, marginBottom: 4, opacity: 0.9 }}>Load 3D Model (GLB)</div>
                <input
                  type="file"
                  accept=".glb,.gltf"
                  onChange={(e) => e.target.files?.[0] && handleGLB(e.target.files[0])}
                />
              </label>

              <label>
                <div style={{ fontSize: 12, marginBottom: 4, opacity: 0.9 }}>
                  Load defects.json <span style={{ opacity: 0.8 }}>{defectCount > 0 ? `(Loaded: ${defectCount})` : ""}</span>
                </div>
                <input
                  type="file"
                  accept=".json"
                  onChange={(e) => e.target.files?.[0] && handleJSON(e.target.files[0])}
                />
              </label>

              <label>
                <div style={{ fontSize: 12, marginBottom: 4, opacity: 0.9 }}>
                  Load oranges.json <span style={{ opacity: 0.8 }}>{oranges.length > 0 ? `(Loaded: ${oranges.length})` : ""}</span>
                </div>
                <input
                  type="file"
                  accept=".json"
                  onChange={(e) => e.target.files?.[0] && handleOrangeJSON(e.target.files[0])}
                />
              </label>

              <label style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <input
                  type="checkbox"
                  checked={markersOn}
                  onChange={(e) => setMarkersOn(e.target.checked)}
                />
                Toggle markers
              </label>

              <label>
                <div style={{ fontSize: 12, marginBottom: 4, opacity: 0.9 }}>View Mode</div>
                <select
                  value={viewMode}
                  onChange={(e) => setViewMode(e.target.value)}
                  style={{ width: "100%", padding: 6, borderRadius: 8 }}
                >
                  <option value="solid">Solid</option>
                  <option value="wireframe">Wireframe</option>
                  <option value="materialPreview">Material Preview</option>
                  <option value="rendered">Rendered</option>
                </select>
              </label>

              <div style={{ fontSize: 12, opacity: 0.85 }}>
                Tip: Click a marker to view details.
              </div>
            </div>
          </div>
        )}

        <Canvas
            frameloop="demand"
            dpr={[1, 1.5]}
            gl={{ antialias: true, powerPreference: "high-performance" }}
            shadows={viewMode === "rendered"}
            camera={{ position: [1.1, 0.8, 1.1], fov: 50 }}
            onCreated={handleCreated}
          >
          {viewMode === "rendered" || viewMode === "materialPreview" ? (
            <>
              <ambientLight intensity={1.15} />
              <directionalLight position={[2, 3, 2]} intensity={1.6} castShadow={viewMode === "rendered"} />
              <directionalLight position={[-2, 2, -1]} intensity={0.7} />
            </>
          ) : (
            <>
              <ambientLight intensity={1.0} />
              <directionalLight position={[2, 2, 2]} intensity={1.1} />
            </>
          )}

          {glbUrl ? <Model url={glbUrl} onMeshesReady={setMeshes} onSceneReady={setScene} /> : null}

          <ClassificationMarkers
            oranges={viewerOrangeSummaries}
            markerPoints={markerPoints}
            selectedOrange={selectedOrange}
            scene={scene}
            onSelectOrange={(orange) => {
              setSelectedOrange(orange);
              setSelected(null);
            }}
          />

          <Markers
            markers={visibleMarkers}
            visible={markersOn}
            selectedId={selected?.id}
            onSelect={setSelected}
          />

          <OrbitControls
            ref={controlsRef}
            makeDefault
            onChange={() => invalidate()}
          />
        </Canvas>
      </div>

      <div
        style={{
          width: 360,
          borderLeft: "1px solid rgba(255,255,255,0.08)",
          padding: 16,
          overflow: "auto",
          background: "#141414",
          color: "white",
        }}
      >
        <h3 style={{ marginTop: 0, marginBottom: 6 }}>Orange Inspection</h3>

        <div style={{ fontSize: 13, opacity: 0.85, marginBottom: 6 }}>
          Loaded defects: <b>{defectCount}</b>
        </div>

        <div style={{ fontSize: 13, opacity: 0.85, marginBottom: 14 }}>
          View: <b>{selectedOrange ? selectedOrange.orange_id : "All Defects"}</b>
        </div>

        <div style={{ marginBottom: 18 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <div style={{ fontWeight: 700 }}>Oranges</div>
            <button
              onClick={handleShowAllDefects}
              style={{
                padding: "6px 10px",
                borderRadius: 8,
                border: "1px solid rgba(255,255,255,0.14)",
                background: "rgba(255,255,255,0.08)",
                color: "white",
                cursor: "pointer",
              }}
            >
              Show All Defects
            </button>
          </div>

          <div style={{ display: "grid", gap: 8 }}>
            {viewerOrangeSummaries.map((orange) => (
              <button
                key={orange.orange_id}
                onClick={() => {
                  setSelectedOrange(orange);
                  setSelected(null);
                }}
                style={{
                  textAlign: "left",
                  padding: 10,
                  borderRadius: 10,
                  border: "1px solid rgba(255,255,255,0.12)",
                  background:
                    selectedOrange?.orange_id === orange.orange_id
                      ? "rgba(255,255,255,0.14)"
                      : "rgba(255,255,255,0.05)",
                  color: "white",
                  borderLeft: `6px solid ${getClassificationColor(orange.classification)}`,
                }}
              >
                <div><b>{orange.orange_id}</b></div>
                <div style={{ fontSize: 12, opacity: 0.9 }}>
                  Marker {orange.marker_position} •{" "}
                  <span style={{ color: getClassificationColor(orange.classification), fontWeight: 700 }}>
                    {orange.classification}
                  </span>
                </div>
              </button>
            ))}
          </div>
        </div>

        {selectedOrangeSummary && (
          <div style={{ display: "grid", gap: 8, marginBottom: 18, fontSize: 14 }}>
            <div><b>Selected Orange:</b> {selectedOrangeSummary.orange_id}</div>
            <div>
              <b>Classification:</b>{" "}
              <span style={{ color: getClassificationColor(selectedOrangeSummary.classification), fontWeight: 700 }}>
                {selectedOrangeSummary.classification}
              </span>
            </div>
            <div><b>Defect Count:</b> {selectedOrangeSummary.defect_count}</div>
            <div><b>Visible Markers:</b> {selectedOrangeSummary.visible_marker_count ?? 0}</div>
            <div><b>Affected Area %:</b> {selectedOrangeSummary.affected_area_pct}</div>
            <div><b>Defect Types:</b> {(selectedOrangeSummary.defect_types || []).join(", ") || "None"}</div>
          </div>
        )}
        
        {!selected ? (
          <div style={{ color: "rgba(255,255,255,0.7)" }}>
            No marker selected. Click a marker to inspect it.
          </div>
        ) : (
          <div style={{ display: "grid", gap: 10, fontSize: 14 }}>
            <div>
              <b>ID:</b> {selected.id}
            </div>

            {selected.orange_id && (
              <div>
                <b>Orange ID:</b> {selected.orange_id}
              </div>
            )}

            {selected.marker_position != null && (
              <div>
                <b>Marker Position:</b> {selected.marker_position}
              </div>
            )}

            {selected.defect_type && (
              <div>
                <b>Defect Type:</b> {selected.defect_type}
              </div>
            )}

            {selected.area_px != null && (
              <div>
                <b>Area (px):</b> {selected.area_px}
              </div>
            )}

            {selected.severity != null && (
              <div>
                <b>Severity:</b> {Number(selected.severity).toFixed(2)}
              </div>
            )}

            {selected.bbox_px && (
              <div>
                <b>BBox (x,y,w,h):</b>
                <div style={{ fontFamily: "monospace", opacity: 0.95 }}>
                  {JSON.stringify(selected.bbox_px)}
                </div>
              </div>
            )}

            {selected.centroid_px && (
              <div>
                <b>Centroid (px):</b>
                <div style={{ fontFamily: "monospace", opacity: 0.95 }}>
                  {JSON.stringify(selected.centroid_px)}
                </div>
              </div>
            )}

            {selected.img_size && (
              <div>
                <b>Image size:</b>
                <div style={{ fontFamily: "monospace", opacity: 0.95 }}>
                  {JSON.stringify(selected.img_size)}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}