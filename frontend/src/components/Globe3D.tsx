import React, { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import * as topojson from 'topojson-client'
import worldAtlas from 'world-atlas/countries-110m.json'
import { NUMERIC_TO_ISO3, RISK_COLORS, RISK_FILL_RGBA } from '../data/isoMap'
import type { CountrySummary, ThreatArc } from '../types'

interface Globe3DProps {
  countries: CountrySummary[]
  threatArcs: ThreatArc[]
  selectedIso: string | null
  selectedArcId?: string | null
  onSelectCountry: (iso: string) => void
  showMissiles: boolean
  autoRotate: boolean
  salvoTrigger: number
  simulatedRiskOverride?: { iso: string; risk_score: number; pred_label: CountrySummary['pred_label'] } | null
}

interface GeoFeature {
  iso3: string
  name: string
  polygons: number[][][][]
  centroid: [number, number]
  bbox: [number, number, number, number]
}

const GLOBE_RADIUS = 100

function latLngToVec3(lat: number, lng: number, radius = GLOBE_RADIUS): THREE.Vector3 {
  const phi = (90 - lat) * (Math.PI / 180)
  const theta = (lng + 180) * (Math.PI / 180)
  const x = -radius * Math.sin(phi) * Math.cos(theta)
  const z = radius * Math.sin(phi) * Math.sin(theta)
  const y = radius * Math.cos(phi)
  return new THREE.Vector3(x, y, z)
}

function vec3ToLatLng(v: THREE.Vector3): [number, number] {
  const r = v.length()
  const phi = Math.acos(THREE.MathUtils.clamp(v.y / r, -1, 1))
  const lat = 90 - (phi * 180) / Math.PI
  const theta = Math.atan2(v.z, -v.x)
  let lng = (theta * 180) / Math.PI - 180
  if (lng < -180) lng += 360
  if (lng > 180) lng -= 360
  return [lat, lng]
}

function pointInRing(lng: number, lat: number, ring: number[][]): boolean {
  let inside = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0], yi = ring[i][1]
    const xj = ring[j][0], yj = ring[j][1]
    const intersect = yi > lat !== yj > lat && lng < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi
    if (intersect) inside = !inside
  }
  return inside
}

function pointInFeature(lng: number, lat: number, feat: GeoFeature): boolean {
  const [minLng, minLat, maxLng, maxLat] = feat.bbox
  if (lng < minLng || lng > maxLng || lat < minLat || lat > maxLat) return false
  for (const poly of feat.polygons) {
    if (poly.length > 0 && pointInRing(lng, lat, poly[0])) {
      let inHole = false
      for (let h = 1; h < poly.length; h++) {
        if (pointInRing(lng, lat, poly[h])) {
          inHole = true
          break
        }
      }
      if (!inHole) return true
    }
  }
  return false
}

function buildGeoFeatures(): GeoFeature[] {
  const topo = worldAtlas as unknown as Parameters<typeof topojson.feature>[0]
  const obj = (worldAtlas as unknown as { objects: { countries: Parameters<typeof topojson.feature>[1] } }).objects.countries
  const fc = topojson.feature(topo, obj) as unknown as {
    features: Array<{
      id?: string | number
      properties?: { name?: string }
      geometry: { type: string; coordinates: unknown }
    }>
  }

  const out: GeoFeature[] = []
  for (const f of fc.features) {
    const rawId = String(f.id ?? '').padStart(3, '0')
    const iso3 = NUMERIC_TO_ISO3[rawId] || NUMERIC_TO_ISO3[String(f.id ?? '')] || ''
    if (!iso3 || !f.geometry) continue

    const polys: number[][][][] =
      f.geometry.type === 'Polygon'
        ? [f.geometry.coordinates as number[][][]]
        : (f.geometry.coordinates as number[][][][])

    let minLng = 180, maxLng = -180, minLat = 90, maxLat = -90
    let sumLng = 0, sumLat = 0, cnt = 0
    let bestRing = polys[0]?.[0] || []
    for (const p of polys) {
      if (p[0] && p[0].length > bestRing.length) bestRing = p[0]
      for (const ring of p) {
        for (const [lng, lat] of ring) {
          if (lng < minLng) minLng = lng
          if (lng > maxLng) maxLng = lng
          if (lat < minLat) minLat = lat
          if (lat > maxLat) maxLat = lat
        }
      }
    }
    for (const [lng, lat] of bestRing) {
      sumLng += lng
      sumLat += lat
      cnt++
    }
    const centroid: [number, number] =
      cnt > 0 ? [sumLng / cnt, sumLat / cnt] : [(minLng + maxLng) / 2, (minLat + maxLat) / 2]
    out.push({
      iso3,
      name: f.properties?.name || iso3,
      polygons: polys,
      centroid,
      bbox: [minLng, minLat, maxLng, maxLat],
    })
  }
  return out
}

/** Build a detailed multi-part 3D missile mesh (nose cone + fuselage + 4 delta fins + plasma thruster) */
function createMissileMesh(accentColor: number): {
  group: THREE.Group
  plume: THREE.Mesh
} {
  const group = new THREE.Group()

  // Fuselage
  const bodyGeo = new THREE.CylinderGeometry(0.42, 0.48, 2.5, 10)
  const bodyMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc })
  const body = new THREE.Mesh(bodyGeo, bodyMat)
  group.add(body)

  // Aerodynamic Warhead Nose Cone
  const noseGeo = new THREE.ConeGeometry(0.45, 1.35, 10)
  noseGeo.translate(0, 1.9, 0)
  const noseMat = new THREE.MeshBasicMaterial({ color: accentColor })
  const nose = new THREE.Mesh(noseGeo, noseMat)
  group.add(nose)

  // 4 Stabilizer Delta Fins
  const finGeo = new THREE.BoxGeometry(0.12, 0.9, 1.15)
  const finMat = new THREE.MeshBasicMaterial({ color: accentColor })
  for (let i = 0; i < 2; i++) {
    const fin = new THREE.Mesh(finGeo, finMat)
    fin.position.y = -0.85
    fin.rotation.y = (i * Math.PI) / 2
    group.add(fin)
  }

  // Glowing Exhaust Plume Core
  const plumeGeo = new THREE.ConeGeometry(0.55, 2.2, 10)
  plumeGeo.rotateX(Math.PI)
  plumeGeo.translate(0, -2.25, 0)
  const plumeMat = new THREE.MeshBasicMaterial({
    color: 0xfef08a,
    transparent: true,
    opacity: 0.92,
    blending: THREE.AdditiveBlending,
  })
  const plume = new THREE.Mesh(plumeGeo, plumeMat)
  group.add(plume)

  return { group, plume }
}

export const Globe3D: React.FC<Globe3DProps> = ({
  countries,
  threatArcs,
  selectedIso,
  selectedArcId,
  onSelectCountry,
  showMissiles,
  autoRotate,
  salvoTrigger,
  simulatedRiskOverride,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const [hovered, setHovered] = useState<{ country: CountrySummary; x: number; y: number } | null>(null)

  const geoFeatures = useMemo(() => buildGeoFeatures(), [])

  const countryMap = useMemo(() => {
    const m = new Map<string, CountrySummary>()
    for (const c of countries) {
      if (simulatedRiskOverride && c.iso_code === simulatedRiskOverride.iso) {
        m.set(c.iso_code, {
          ...c,
          risk_score: simulatedRiskOverride.risk_score,
          pred_label: simulatedRiskOverride.pred_label,
        })
      } else {
        m.set(c.iso_code, c)
      }
    }
    return m
  }, [countries, simulatedRiskOverride])

  const centroidMap = useMemo(() => {
    const m = new Map<string, [number, number]>()
    for (const f of geoFeatures) {
      m.set(f.iso3, f.centroid)
    }
    return m
  }, [geoFeatures])

  const countryMapRef = useRef(countryMap)
  countryMapRef.current = countryMap
  const selectedIsoRef = useRef(selectedIso)
  selectedIsoRef.current = selectedIso
  const hoveredIsoRef = useRef<string | null>(null)
  const autoRotateRef = useRef(autoRotate)
  autoRotateRef.current = autoRotate
  const showMissilesRef = useRef(showMissiles)
  showMissilesRef.current = showMissiles
  const onSelectRef = useRef(onSelectCountry)
  onSelectRef.current = onSelectCountry

  const textureCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const textureRef = useRef<THREE.CanvasTexture | null>(null)
  const beaconsGroupRef = useRef<THREE.Group | null>(null)
  const missilesGroupRef = useRef<THREE.Group | null>(null)
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)
  const flyTargetRef = useRef<THREE.Vector3 | null>(null)

  const radarPulsesRef = useRef<Array<{ mesh: THREE.Mesh; phase: number; speed: number }>>([])
  const selectedReticleRef = useRef<THREE.Group | null>(null)

  const missileAnimItemsRef = useRef<
    Array<{
      curve: THREE.QuadraticBezierCurve3
      missileGroup: THREE.Group
      plume: THREE.Mesh
      trailLine: THREE.Line
      trailPositions: Float32Array
      launchRing: THREE.Mesh
      targetReticle: THREE.Mesh
      impactRing1: THREE.Mesh
      impactRing2: THREE.Mesh
      impactCore: THREE.Mesh
      progress: number
      speed: number
    }>
  >([])

  const repaintTexture = (hoveredIso: string | null) => {
    const canvas = textureCanvasRef.current
    const tex = textureRef.current
    if (!canvas || !tex) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const W = canvas.width
    const H = canvas.height

    const grad = ctx.createLinearGradient(0, 0, 0, H)
    grad.addColorStop(0, '#030712')
    grad.addColorStop(0.5, '#071329')
    grad.addColorStop(1, '#030712')
    ctx.fillStyle = grad
    ctx.fillRect(0, 0, W, H)

    // Tactical lat/lng graticule
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)'
    ctx.lineWidth = 1
    for (let lng = -180; lng <= 180; lng += 15) {
      const x = ((lng + 180) / 360) * W
      ctx.beginPath()
      ctx.moveTo(x, 0)
      ctx.lineTo(x, H)
      ctx.stroke()
    }
    for (let lat = -75; lat <= 75; lat += 15) {
      const y = ((90 - lat) / 180) * H
      ctx.beginPath()
      ctx.moveTo(0, y)
      ctx.lineTo(W, y)
      ctx.stroke()
    }

    const cMap = countryMapRef.current
    const sel = selectedIsoRef.current

    for (const feat of geoFeatures) {
      const c = cMap.get(feat.iso3)
      const isSel = feat.iso3 === sel
      const isHov = feat.iso3 === hoveredIso

      ctx.beginPath()
      for (const poly of feat.polygons) {
        for (const ring of poly) {
          ring.forEach(([lng, lat], idx) => {
            const x = ((lng + 180) / 360) * W
            const y = ((90 - lat) / 180) * H
            if (idx === 0) ctx.moveTo(x, y)
            else ctx.lineTo(x, y)
          })
          ctx.closePath()
        }
      }

      if (c) {
        ctx.fillStyle = isSel
          ? 'rgba(34, 211, 238, 0.78)'
          : isHov
            ? 'rgba(56, 189, 248, 0.58)'
            : RISK_FILL_RGBA[c.pred_label]
        ctx.fill()
        ctx.strokeStyle = isSel
          ? '#a5f3fc'
          : isHov
            ? '#e0f2fe'
            : RISK_COLORS[c.pred_label]
        ctx.lineWidth = isSel ? 2.6 : isHov ? 1.8 : 0.95
        ctx.stroke()
      } else {
        ctx.fillStyle = 'rgba(30, 41, 59, 0.45)'
        ctx.fill()
        ctx.strokeStyle = 'rgba(100, 116, 139, 0.35)'
        ctx.lineWidth = 0.7
        ctx.stroke()
      }
    }

    tex.needsUpdate = true
  }

  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    const width = container.clientWidth
    const height = container.clientHeight

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 2000)
    camera.position.set(0, 65, 255)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.06
    controls.rotateSpeed = 0.65
    controls.zoomSpeed = 0.85
    controls.minDistance = 135
    controls.maxDistance = 420
    controls.enablePan = false

    scene.add(new THREE.AmbientLight(0x94a3b8, 1.4))
    const dirLight = new THREE.DirectionalLight(0x38bdf8, 1.45)
    dirLight.position.set(160, 120, 180)
    scene.add(dirLight)
    const rimLight = new THREE.DirectionalLight(0xf43f5e, 0.5)
    rimLight.position.set(-180, -80, -140)
    scene.add(rimLight)

    // Starfield
    const starGeo = new THREE.BufferGeometry()
    const starCount = 2000
    const starPos = new Float32Array(starCount * 3)
    for (let i = 0; i < starCount; i++) {
      const r = 520 + Math.random() * 480
      const theta = Math.random() * Math.PI * 2
      const phi = Math.acos(2 * Math.random() - 1)
      starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta)
      starPos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta)
      starPos[i * 3 + 2] = r * Math.cos(phi)
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3))
    const starMat = new THREE.PointsMaterial({ color: 0x94a3b8, size: 1.35, transparent: true, opacity: 0.72 })
    const stars = new THREE.Points(starGeo, starMat)
    scene.add(stars)

    // Dynamic Earth Canvas Texture
    const canvas = document.createElement('canvas')
    canvas.width = 2048
    canvas.height = 1024
    textureCanvasRef.current = canvas
    const tex = new THREE.CanvasTexture(canvas)
    tex.anisotropy = 8
    textureRef.current = tex

    const globeGeo = new THREE.SphereGeometry(GLOBE_RADIUS, 72, 72)
    const globeMat = new THREE.MeshPhongMaterial({
      map: tex,
      specular: new THREE.Color(0x1e293b),
      shininess: 20,
    })
    const globeMesh = new THREE.Mesh(globeGeo, globeMat)
    scene.add(globeMesh)

    // Atmospheric Fresnel Glow
    const atmosGeo = new THREE.SphereGeometry(GLOBE_RADIUS * 1.08, 64, 64)
    const atmosMat = new THREE.ShaderMaterial({
      vertexShader: `
        varying vec3 vNormal;
        void main() {
          vNormal = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vNormal;
        void main() {
          float intensity = pow(0.67 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.2);
          gl_FragColor = vec4(0.14, 0.72, 0.98, 1.0) * intensity * 0.9;
        }
      `,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
    })
    scene.add(new THREE.Mesh(atmosGeo, atmosMat))

    // Dual Orbital Reconnaissance Rings + Moving Satellites
    const orbitGroup1 = new THREE.Group()
    const ring1 = new THREE.Mesh(
      new THREE.RingGeometry(GLOBE_RADIUS * 1.24, GLOBE_RADIUS * 1.244, 128),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.16, side: THREE.DoubleSide })
    )
    ring1.rotation.x = Math.PI / 2
    orbitGroup1.add(ring1)
    const sat1 = new THREE.Mesh(
      new THREE.SphereGeometry(0.9, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0x67e8f9 })
    )
    sat1.position.set(GLOBE_RADIUS * 1.242, 0, 0)
    orbitGroup1.add(sat1)
    orbitGroup1.rotation.x = 0.35
    orbitGroup1.rotation.z = 0.22
    scene.add(orbitGroup1)

    const orbitGroup2 = new THREE.Group()
    const ring2 = new THREE.Mesh(
      new THREE.RingGeometry(GLOBE_RADIUS * 1.31, GLOBE_RADIUS * 1.313, 128),
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.11, side: THREE.DoubleSide })
    )
    ring2.rotation.x = Math.PI / 2
    orbitGroup2.add(ring2)
    const sat2 = new THREE.Mesh(
      new THREE.SphereGeometry(0.8, 8, 8),
      new THREE.MeshBasicMaterial({ color: 0xfb7185 })
    )
    sat2.position.set(-GLOBE_RADIUS * 1.311, 0, 0)
    orbitGroup2.add(sat2)
    orbitGroup2.rotation.x = -0.45
    orbitGroup2.rotation.z = -0.3
    scene.add(orbitGroup2)

    const beaconsGroup = new THREE.Group()
    scene.add(beaconsGroup)
    beaconsGroupRef.current = beaconsGroup

    const missilesGroup = new THREE.Group()
    scene.add(missilesGroup)
    missilesGroupRef.current = missilesGroup

    repaintTexture(null)

    const raycaster = new THREE.Raycaster()
    const mouse = new THREE.Vector2()
    let pointerDownPos = { x: 0, y: 0 }

    const handlePointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY }
      flyTargetRef.current = null
    }

    const findCountryAtPointer = (clientX: number, clientY: number): GeoFeature | null => {
      const rect = renderer.domElement.getBoundingClientRect()
      mouse.x = ((clientX - rect.left) / rect.width) * 2 - 1
      mouse.y = -((clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(mouse, camera)
      const hits = raycaster.intersectObject(globeMesh)
      if (hits.length === 0) return null
      const [lat, lng] = vec3ToLatLng(hits[0].point)
      for (const feat of geoFeatures) {
        if (pointInFeature(lng, lat, feat)) return feat
      }
      return null
    }

    const handlePointerMove = (e: PointerEvent) => {
      const feat = findCountryAtPointer(e.clientX, e.clientY)
      const iso = feat?.iso3 || null
      if (iso !== hoveredIsoRef.current) {
        hoveredIsoRef.current = iso
        repaintTexture(iso)
      }
      if (iso && countryMapRef.current.has(iso)) {
        const c = countryMapRef.current.get(iso)!
        renderer.domElement.style.cursor = 'pointer'
        setHovered({ country: c, x: e.clientX, y: e.clientY })
      } else {
        renderer.domElement.style.cursor = 'grab'
        setHovered(null)
      }
    }

    const handlePointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y)
      if (dist > 6) return
      const feat = findCountryAtPointer(e.clientX, e.clientY)
      if (feat && countryMapRef.current.has(feat.iso3)) {
        onSelectRef.current(feat.iso3)
      }
    }

    renderer.domElement.addEventListener('pointerdown', handlePointerDown)
    renderer.domElement.addEventListener('pointermove', handlePointerMove)
    renderer.domElement.addEventListener('pointerup', handlePointerUp)

    const handleResize = () => {
      if (!container) return
      const w = container.clientWidth
      const h = container.clientHeight
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', handleResize)

    let rafId = 0
    const clock = new THREE.Clock()

    const animate = () => {
      rafId = requestAnimationFrame(animate)
      const dt = Math.min(clock.getDelta(), 0.05)
      const elapsed = clock.elapsedTime

      if (autoRotateRef.current && !flyTargetRef.current) {
        controls.autoRotate = true
        controls.autoRotateSpeed = 0.42
      } else {
        controls.autoRotate = false
      }

      if (flyTargetRef.current) {
        camera.position.lerp(flyTargetRef.current, 0.075)
        if (camera.position.distanceTo(flyTargetRef.current) < 1.5) {
          flyTargetRef.current = null
        }
      }

      // Orbit satellites
      orbitGroup1.rotation.y += dt * 0.22
      orbitGroup2.rotation.y -= dt * 0.16

      // Animate Critical/High radar pulse rings on surface
      for (const rp of radarPulsesRef.current) {
        rp.phase = (rp.phase + dt * rp.speed) % 1
        const sc = 0.5 + rp.phase * 2.6
        rp.mesh.scale.set(sc, sc, 1)
        const mat = rp.mesh.material as THREE.MeshBasicMaterial
        mat.opacity = 0.75 * (1 - rp.phase)
      }

      // Rotate selected country reticle
      if (selectedReticleRef.current) {
        selectedReticleRef.current.children.forEach((ch, idx) => {
          ch.rotation.z += dt * (idx === 0 ? 0.9 : -1.3)
        })
      }

      // Animate Multi-Stage Ballistic Missiles & Dual Impact Shockwaves
      const mGroup = missilesGroupRef.current
      if (mGroup) {
        mGroup.visible = showMissilesRef.current
        if (showMissilesRef.current) {
          const TRAIL_PTS = 26
          for (const item of missileAnimItemsRef.current) {
            item.progress += dt * item.speed
            if (item.progress > 1.38) {
              item.progress = 0
            }

            const t = Math.min(item.progress, 1)
            const pos = item.curve.getPoint(t)
            const tangent = item.curve.getTangent(Math.min(t + 0.008, 1)).normalize()

            // Launch pad flash (0.0 .. 0.22)
            if (item.progress < 0.25) {
              const lp = item.progress / 0.25
              item.launchRing.visible = true
              const lScale = 0.6 + lp * 2.8
              item.launchRing.scale.set(lScale, lScale, 1)
              ;(item.launchRing.material as THREE.MeshBasicMaterial).opacity = 0.85 * (1 - lp)
            } else {
              item.launchRing.visible = false
            }

            // Target lock reticle rotates continuously
            item.targetReticle.rotation.z += dt * 1.4

            // Missile flight phase (0.0 .. 1.0)
            if (item.progress <= 1.0) {
              item.missileGroup.visible = true
              item.missileGroup.position.copy(pos)
              item.missileGroup.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tangent)

              // Flickering plasma exhaust plume
              const flicker = 0.85 + Math.sin(elapsed * 38 + item.progress * 20) * 0.28
              item.plume.scale.set(1, flicker, 1)

              // Smooth vertex-colored exhaust trail
              for (let k = 0; k < TRAIL_PTS; k++) {
                const tk = Math.max(0, t - (k / TRAIL_PTS) * 0.22)
                const pk = item.curve.getPoint(tk)
                item.trailPositions[k * 3] = pk.x
                item.trailPositions[k * 3 + 1] = pk.y
                item.trailPositions[k * 3 + 2] = pk.z
              }
              item.trailLine.geometry.attributes.position.needsUpdate = true
              item.trailLine.visible = true
            } else {
              item.missileGroup.visible = false
              item.trailLine.visible = false
            }

            // Multi-wave impact detonation & shockwaves (0.94 .. 1.38)
            if (item.progress >= 0.94) {
              const imp = (item.progress - 0.94) / 0.44

              // Core flash sphere
              item.impactCore.visible = imp < 0.55
              const coreScale = 0.8 + imp * 5.2
              item.impactCore.scale.setScalar(coreScale)
              ;(item.impactCore.material as THREE.MeshBasicMaterial).opacity = Math.max(
                0,
                0.95 * (1 - imp / 0.55)
              )

              // Primary shockwave ring
              item.impactRing1.visible = true
              const s1 = 0.7 + imp * 4.8
              item.impactRing1.scale.set(s1, s1, 1)
              ;(item.impactRing1.material as THREE.MeshBasicMaterial).opacity = Math.max(0, 0.95 * (1 - imp))

              // Secondary delayed shockwave ring
              if (imp > 0.18) {
                const imp2 = (imp - 0.18) / 0.82
                item.impactRing2.visible = true
                const s2 = 0.5 + imp2 * 3.8
                item.impactRing2.scale.set(s2, s2, 1)
                ;(item.impactRing2.material as THREE.MeshBasicMaterial).opacity = Math.max(
                  0,
                  0.75 * (1 - imp2)
                )
              } else {
                item.impactRing2.visible = false
              }
            } else {
              item.impactCore.visible = false
              item.impactRing1.visible = false
              item.impactRing2.visible = false
            }
          }
        }
      }

      stars.rotation.y += dt * 0.008
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      cancelAnimationFrame(rafId)
      window.removeEventListener('resize', handleResize)
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown)
      renderer.domElement.removeEventListener('pointermove', handlePointerMove)
      renderer.domElement.removeEventListener('pointerup', handlePointerUp)
      controls.dispose()
      renderer.dispose()
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement)
      }
    }
  }, [geoFeatures])

  // Update texture, 3D risk pillars, radar pulses, and selected reticle
  useEffect(() => {
    repaintTexture(hoveredIsoRef.current)

    const bGroup = beaconsGroupRef.current
    if (!bGroup) return
    while (bGroup.children.length > 0) {
      bGroup.remove(bGroup.children[0])
    }
    radarPulsesRef.current = []
    selectedReticleRef.current = null

    for (const c of countries) {
      const effective = countryMap.get(c.iso_code) || c
      const centroid = centroidMap.get(c.iso_code)
      if (!centroid) continue

      const isCrit = effective.pred_label === 'Critical'
      const isHigh = effective.pred_label === 'High'
      const isSelected = c.iso_code === selectedIso
      if (!isCrit && !isHigh && !isSelected) continue

      const [lng, lat] = centroid
      const basePos = latLngToVec3(lat, lng, GLOBE_RADIUS)
      const height = isSelected ? 17 : 3.5 + (effective.risk_score / 100) * 12.5
      const colorHex = isSelected ? 0x22d3ee : isCrit ? 0xef4444 : 0xf97316

      // Glowing Risk Pillar
      const pillarGeo = new THREE.CylinderGeometry(0.24, 0.52, height, 8)
      pillarGeo.translate(0, height / 2, 0)
      const pillarMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: isSelected ? 0.95 : 0.8,
      })
      const pillar = new THREE.Mesh(pillarGeo, pillarMat)
      pillar.position.copy(basePos)
      pillar.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), basePos.clone().normalize())
      bGroup.add(pillar)

      // Tip Orb
      const orb = new THREE.Mesh(
        new THREE.SphereGeometry(isSelected ? 0.95 : 0.65, 10, 10),
        new THREE.MeshBasicMaterial({ color: colorHex })
      )
      orb.position.copy(latLngToVec3(lat, lng, GLOBE_RADIUS + height))
      bGroup.add(orb)

      // Pulsing Radar Halo for Critical states
      if (isCrit) {
        const pulseGeo = new THREE.RingGeometry(1.0, 1.55, 24)
        const pulseMat = new THREE.MeshBasicMaterial({
          color: 0xef4444,
          transparent: true,
          opacity: 0.7,
          side: THREE.DoubleSide,
        })
        const pulseMesh = new THREE.Mesh(pulseGeo, pulseMat)
        pulseMesh.position.copy(basePos).normalize().multiplyScalar(GLOBE_RADIUS + 0.45)
        pulseMesh.lookAt(basePos.clone().multiplyScalar(2))
        bGroup.add(pulseMesh)
        radarPulsesRef.current.push({
          mesh: pulseMesh,
          phase: Math.random(),
          speed: 0.45 + Math.random() * 0.25,
        })
      }

      // Rotating Target Bracket for Selected Country
      if (isSelected) {
        const reticleGroup = new THREE.Group()
        const r1 = new THREE.Mesh(
          new THREE.RingGeometry(2.6, 3.0, 6),
          new THREE.MeshBasicMaterial({ color: 0x67e8f9, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
        )
        const r2 = new THREE.Mesh(
          new THREE.RingGeometry(3.6, 3.9, 4),
          new THREE.MeshBasicMaterial({ color: 0x22d3ee, side: THREE.DoubleSide, transparent: true, opacity: 0.65 })
        )
        reticleGroup.add(r1, r2)
        reticleGroup.position.copy(basePos).normalize().multiplyScalar(GLOBE_RADIUS + 0.65)
        reticleGroup.lookAt(basePos.clone().multiplyScalar(2))
        bGroup.add(reticleGroup)
        selectedReticleRef.current = reticleGroup
      }
    }
  }, [countries, countryMap, centroidMap, selectedIso])

  // Fly camera to selected country
  useEffect(() => {
    if (!selectedIso || !cameraRef.current) return
    const centroid = centroidMap.get(selectedIso)
    if (!centroid) return
    const [lng, lat] = centroid
    const dist = cameraRef.current.position.length()
    flyTargetRef.current = latLngToVec3(lat, lng, Math.max(172, Math.min(dist, 235)))
  }, [selectedIso, centroidMap])

  // Fly camera to frame selected Threat Arc corridor
  useEffect(() => {
    if (!selectedArcId || !cameraRef.current) return
    const arc = threatArcs.find((a) => a.id === selectedArcId)
    if (!arc) return
    const src = centroidMap.get(arc.source_iso)
    const dst = centroidMap.get(arc.target_iso)
    if (!src || !dst) return
    const p1 = latLngToVec3(src[1], src[0], GLOBE_RADIUS)
    const p2 = latLngToVec3(dst[1], dst[0], GLOBE_RADIUS)
    const mid = p1.add(p2).multiplyScalar(0.5).normalize()
    flyTargetRef.current = mid.multiplyScalar(215)
  }, [selectedArcId, threatArcs, centroidMap])

  // Build Multi-Stage Ballistic Missile Arcs
  useEffect(() => {
    const mGroup = missilesGroupRef.current
    if (!mGroup) return
    while (mGroup.children.length > 0) {
      mGroup.remove(mGroup.children[0])
    }
    missileAnimItemsRef.current = []

    const activeArcs = [...threatArcs]

    if (salvoTrigger > 0) {
      const criticals = countries
        .filter((c) => c.pred_label === 'Critical' || c.pred_label === 'High')
        .sort((a, b) => b.risk_score - a.risk_score)
        .slice(0, 7)
      for (let i = 0; i < criticals.length - 1; i++) {
        const src = criticals[i]
        const dst = criticals[(i + 1) % criticals.length]
        if (!activeArcs.some((a) => a.source_iso === src.iso_code && a.target_iso === dst.iso_code)) {
          activeArcs.push({
            id: `salvo-${src.iso_code}-${dst.iso_code}`,
            source_iso: src.iso_code,
            source_name: src.country,
            target_iso: dst.iso_code,
            target_name: dst.country,
            corridor: 'Simulated Escalation Vector',
            severity: 'Critical',
            combined_risk: (src.risk_score + dst.risk_score) / 2,
            max_risk: Math.max(src.risk_score, dst.risk_score),
            dispute_intensity: 5,
            nuclear_involved: Boolean(src.nuclear_capability || dst.nuclear_capability),
          })
        }
      }
    }

    const TRAIL_PTS = 26

    activeArcs.forEach((arc, idx) => {
      const srcCoord = centroidMap.get(arc.source_iso)
      const dstCoord = centroidMap.get(arc.target_iso)
      if (!srcCoord || !dstCoord) return

      const p1 = latLngToVec3(srcCoord[1], srcCoord[0], GLOBE_RADIUS + 0.55)
      const p2 = latLngToVec3(dstCoord[1], dstCoord[0], GLOBE_RADIUS + 0.55)
      const chordDist = p1.distanceTo(p2)
      const mid = p1.clone().add(p2).multiplyScalar(0.5).normalize()
      const arcAltitude = GLOBE_RADIUS + Math.min(62, Math.max(18, chordDist * 0.45))
      const ctrl = mid.multiplyScalar(arcAltitude)

      const curve = new THREE.QuadraticBezierCurve3(p1, ctrl, p2)
      const isFocused = selectedArcId === arc.id
      const color = isFocused
        ? 0x22d3ee
        : arc.severity === 'Critical'
          ? 0xef4444
          : arc.severity === 'High'
            ? 0xf97316
            : 0xf59e0b

      // Dashed Trajectory Guide Arc
      const guidePts = curve.getPoints(56)
      const guideGeo = new THREE.BufferGeometry().setFromPoints(guidePts)
      const guideMat = new THREE.LineDashedMaterial({
        color,
        dashSize: 2.2,
        gapSize: 1.4,
        transparent: true,
        opacity: isFocused ? 0.78 : selectedArcId ? 0.14 : 0.34,
      })
      const guideLine = new THREE.Line(guideGeo, guideMat)
      guideLine.computeLineDistances()
      mGroup.add(guideLine)

      // Detailed Multi-Part 3D Missile
      const { group: missileGroup, plume } = createMissileMesh(color)
      if (isFocused) missileGroup.scale.setScalar(1.3)
      mGroup.add(missileGroup)

      // Vertex-Colored Exhaust Trail Ribbon (white-gold head -> accent tail)
      const trailPositions = new Float32Array(TRAIL_PTS * 3)
      const trailColors = new Float32Array(TRAIL_PTS * 3)
      const cHead = new THREE.Color(0xfef08a)
      const cTail = new THREE.Color(color)
      for (let k = 0; k < TRAIL_PTS; k++) {
        const alpha = 1 - k / (TRAIL_PTS - 1)
        const cMix = cTail.clone().lerp(cHead, alpha * alpha)
        trailColors[k * 3] = cMix.r * alpha
        trailColors[k * 3 + 1] = cMix.g * alpha
        trailColors[k * 3 + 2] = cMix.b * alpha
      }
      const trailGeo = new THREE.BufferGeometry()
      trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3))
      trailGeo.setAttribute('color', new THREE.BufferAttribute(trailColors, 3))
      const trailMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
      })
      const trailLine = new THREE.Line(trailGeo, trailMat)
      mGroup.add(trailLine)

      // Launch Pad Pulse Ring at Origin
      const launchRing = new THREE.Mesh(
        new THREE.RingGeometry(0.8, 1.4, 20),
        new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.8, side: THREE.DoubleSide })
      )
      launchRing.position.copy(p1).normalize().multiplyScalar(GLOBE_RADIUS + 0.6)
      launchRing.lookAt(p1.clone().multiplyScalar(2))
      launchRing.visible = false
      mGroup.add(launchRing)

      // Target Lock-On Reticle at Destination
      const targetReticle = new THREE.Mesh(
        new THREE.RingGeometry(1.3, 1.75, 4),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.65, side: THREE.DoubleSide })
      )
      targetReticle.position.copy(p2).normalize().multiplyScalar(GLOBE_RADIUS + 0.6)
      targetReticle.lookAt(p2.clone().multiplyScalar(2))
      mGroup.add(targetReticle)

      // Dual Impact Shockwave Rings + Detonation Core
      const impactRing1 = new THREE.Mesh(
        new THREE.RingGeometry(1.0, 1.85, 28),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95, side: THREE.DoubleSide })
      )
      impactRing1.position.copy(p2).normalize().multiplyScalar(GLOBE_RADIUS + 0.65)
      impactRing1.lookAt(p2.clone().multiplyScalar(2))
      impactRing1.visible = false
      mGroup.add(impactRing1)

      const impactRing2 = new THREE.Mesh(
        new THREE.RingGeometry(0.9, 1.55, 28),
        new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
      )
      impactRing2.position.copy(p2).normalize().multiplyScalar(GLOBE_RADIUS + 0.7)
      impactRing2.lookAt(p2.clone().multiplyScalar(2))
      impactRing2.visible = false
      mGroup.add(impactRing2)

      const impactCore = new THREE.Mesh(
        new THREE.SphereGeometry(0.95, 12, 12),
        new THREE.MeshBasicMaterial({
          color: 0xfef08a,
          transparent: true,
          opacity: 0.95,
          blending: THREE.AdditiveBlending,
        })
      )
      impactCore.position.copy(p2).normalize().multiplyScalar(GLOBE_RADIUS + 0.8)
      impactCore.visible = false
      mGroup.add(impactCore)

      missileAnimItemsRef.current.push({
        curve,
        missileGroup,
        plume,
        trailLine,
        trailPositions,
        launchRing,
        targetReticle,
        impactRing1,
        impactRing2,
        impactCore,
        progress: (idx * 0.19) % 1,
        speed: salvoTrigger > 0 ? 0.34 + (idx % 3) * 0.07 : 0.22 + (idx % 3) * 0.05,
      })
    })
  }, [threatArcs, countries, centroidMap, salvoTrigger, selectedArcId])

  return (
    <div className="relative w-full h-full select-none">
      <div ref={mountRef} className="w-full h-full" />

      {/* Tactical Hover Tooltip */}
      {hovered && (
        <div
          className="fixed z-50 pointer-events-none glass-panel rounded-xl px-3.5 py-2.5 min-w-[215px] border border-cyan-500/30"
          style={{
            left: Math.min(hovered.x + 16, window.innerWidth - 245),
            top: Math.max(hovered.y - 20, 16),
          }}
        >
          <div className="flex items-center justify-between gap-3 mb-1">
            <span className="font-display font-semibold text-sm text-white">
              {hovered.country.country}
            </span>
            <span className="font-mono-num text-[11px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
              {hovered.country.iso_code}
            </span>
          </div>
          <div className="text-[11px] text-slate-400 mb-2">{hovered.country.region}</div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">ML Risk Score</span>
            <span
              className="font-mono-num font-bold"
              style={{ color: RISK_COLORS[hovered.country.pred_label] }}
            >
              {hovered.country.risk_score.toFixed(1)} / 100 ({hovered.country.pred_label})
            </span>
          </div>
          <div className="mt-1.5 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full transition-all"
              style={{
                width: `${Math.min(100, hovered.country.risk_score)}%`,
                backgroundColor: RISK_COLORS[hovered.country.pred_label],
              }}
            />
          </div>
          <div className="mt-1.5 text-[10px] text-cyan-300/80">
            Click to open intelligence dossier
          </div>
        </div>
      )}
    </div>
  )
}
