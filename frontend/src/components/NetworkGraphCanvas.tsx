import React, { useEffect, useMemo, useRef, useState } from "react";
import { Maximize2, ZoomIn, ZoomOut } from "lucide-react";
import type { GraphEdge, GraphNode } from "../types/api";
import { formatUSD } from "./BrandLogo";

interface PositionedNode extends GraphNode {
  x: number;
  y: number;
}

interface NetworkGraphCanvasProps {
  nodes: GraphNode[];
  edges: GraphEdge[];
  selectedNodeId: string | null;
  focalNodeId?: string | null;
  onSelectNode: (node: GraphNode) => void;
}

const WIDTH = 960;
const HEIGHT = 520;
const MIN_SCALE = 0.45;
const MAX_SCALE = 3.5;
// Spacious bounds: guarantees node circles, full ID pills, and amount pills never collide
const MIN_EDGE_DISTANCE = 165;
const MAX_EDGE_DISTANCE = 320;

export function fraudScoreToDistance(edge: GraphEdge): number {
  const score = Math.max(
    0,
    Math.min(100, edge.fraud_score ?? (edge.in_cycle ? 80 : edge.is_suspicious ? 65 : 10))
  );
  return MIN_EDGE_DISTANCE + (MAX_EDGE_DISTANCE - MIN_EDGE_DISTANCE) * (1 - score / 100);
}

function computeStaticLayout(
  nodes: GraphNode[],
  edges: GraphEdge[],
  anchorId: string | null
): Map<string, { x: number; y: number }> {
  const pos = new Map<string, { x: number; y: number }>();
  if (nodes.length === 0) return pos;

  const cx = WIDTH / 2;
  const cy = HEIGHT / 2;
  const hubId =
    (anchorId && nodes.some((n) => n.id === anchorId) && anchorId) ||
    [...nodes].sort((a, b) => b.degree - a.degree)[0].id;

  if (nodes.length <= 18) {
    pos.set(hubId, { x: cx, y: cy });

    const edgeByNeighbor = new Map<string, GraphEdge>();
    edges.forEach((e) => {
      if (e.source === hubId) edgeByNeighbor.set(e.target, e);
      if (e.target === hubId) edgeByNeighbor.set(e.source, e);
    });

    const incoming: GraphNode[] = [];
    const outgoing: GraphNode[] = [];
    const others: GraphNode[] = [];

    nodes.forEach((n) => {
      if (n.id === hubId) return;
      const isIn = edges.some((e) => e.source === n.id && e.target === hubId);
      const isOut = edges.some((e) => e.source === hubId && e.target === n.id);
      if (isIn && !isOut) incoming.push(n);
      else if (isOut && !isIn) outgoing.push(n);
      else if (isIn && isOut) {
        if (incoming.length <= outgoing.length) incoming.push(n);
        else outgoing.push(n);
      } else {
        others.push(n);
      }
    });
    others.forEach((n, i) => (i % 2 === 0 ? incoming : outgoing).push(n));

    const placeArc = (row: GraphNode[], centerAngle: number) => {
      const nCount = row.length;
      if (nCount === 0) return;
      const arcSpan = Math.min(Math.PI * 0.84, Math.max(1.25, (nCount - 1) * 0.95));
      row.forEach((n, idx) => {
        const linked = edgeByNeighbor.get(n.id);
        const targetDist = linked ? fraudScoreToDistance(linked) : 230;
        const angle =
          nCount === 1
            ? centerAngle + (centerAngle < 0 ? -0.35 : 0.35)
            : centerAngle - arcSpan / 2 + (arcSpan * idx) / (nCount - 1);
        const rx = targetDist * 1.45;
        const ry = Math.max(138, Math.min(195, targetDist * 0.86));
        pos.set(n.id, {
          x: Math.max(115, Math.min(WIDTH - 115, cx + Math.cos(angle) * rx)),
          y: Math.max(66, Math.min(HEIGHT - 84, cy + Math.sin(angle) * ry)),
        });
      });
    };

    placeArc(incoming, -Math.PI / 2);
    placeArc(outgoing, Math.PI / 2);
  } else {
    nodes.forEach((n, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(nodes.length, 1);
      const rx = 180 + (idx % 3) * 85;
      const ry = 120 + (idx % 3) * 48;
      pos.set(n.id, {
        x: Math.max(110, Math.min(WIDTH - 110, cx + Math.cos(angle) * rx)),
        y: Math.max(65, Math.min(HEIGHT - 84, cy + Math.sin(angle) * ry)),
      });
    });
  }

  const iterations = nodes.length <= 18 ? 55 : 85;
  const nodeIds = nodes.map((n) => n.id);
  const minHorizGap = nodes.length <= 18 ? 215 : 155;
  const minVertGap = nodes.length <= 18 ? 118 : 92;

  for (let iter = 0; iter < iterations; iter++) {
    const fxMap = new Map<string, number>();
    const fyMap = new Map<string, number>();
    nodeIds.forEach((id) => {
      fxMap.set(id, 0);
      fyMap.set(id, 0);
    });

    for (let i = 0; i < nodeIds.length; i++) {
      for (let j = i + 1; j < nodeIds.length; j++) {
        const a = pos.get(nodeIds[i])!;
        const b = pos.get(nodeIds[j])!;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const normX = dx / minHorizGap;
        const normY = dy / minVertGap;
        const ellipDist = Math.hypot(normX, normY);
        if (ellipDist < 1.15) {
          const push = (1.15 - ellipDist) * 28;
          const angle = ellipDist > 0.001 ? Math.atan2(normY, normX) : (i + j) * 0.9;
          const rx = Math.cos(angle) * push * 1.4;
          const ry = Math.sin(angle) * push;
          fxMap.set(nodeIds[i], fxMap.get(nodeIds[i])! + rx);
          fyMap.set(nodeIds[i], fyMap.get(nodeIds[i])! + ry);
          fxMap.set(nodeIds[j], fxMap.get(nodeIds[j])! - rx);
          fyMap.set(nodeIds[j], fyMap.get(nodeIds[j])! - ry);
        }
      }
    }

    for (const edge of edges) {
      const src = pos.get(edge.source);
      const dst = pos.get(edge.target);
      if (!src || !dst || edge.source === edge.target) continue;
      const dx = dst.x - src.x;
      const dy = dst.y - src.y;
      const dist = Math.max(1, Math.hypot(dx, dy));
      const targetDist = fraudScoreToDistance(edge);
      const score = Math.max(0, Math.min(100, edge.fraud_score ?? (edge.is_suspicious ? 65 : 10)));
      const stiffness = 0.045 + (score / 100) * 0.055;
      const force = (dist - targetDist) * stiffness;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      fxMap.set(edge.source, fxMap.get(edge.source)! + fx);
      fyMap.set(edge.source, fyMap.get(edge.source)! + fy);
      fxMap.set(edge.target, fxMap.get(edge.target)! - fx);
      fyMap.set(edge.target, fyMap.get(edge.target)! - fy);
    }

    const damping = 0.42 * (1 - iter / (iterations * 1.3));
    for (const id of nodeIds) {
      if (nodes.length <= 18 && id === hubId) continue;
      const p = pos.get(id)!;
      const fx = fxMap.get(id)! + (cx - p.x) * 0.006;
      const fy = fyMap.get(id)! + (cy - p.y) * 0.006;
      p.x = Math.max(115, Math.min(WIDTH - 115, p.x + fx * damping));
      p.y = Math.max(66, Math.min(HEIGHT - 84, p.y + fy * damping));
    }
  }

  return pos;
}

export const NetworkGraphCanvas: React.FC<NetworkGraphCanvasProps> = ({
  nodes,
  edges,
  selectedNodeId,
  focalNodeId,
  onSelectNode,
}) => {
  const layoutAnchor = focalNodeId ?? selectedNodeId;
  const svgRef = useRef<SVGSVGElement | null>(null);

  // Smooth zoom & pan transform state (in SVG user-space coordinates)
  const [view, setView] = useState({ scale: 1, tx: 0, ty: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [animateTransition, setAnimateTransition] = useState(false);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);

  const dragStateRef = useRef<{
    active: boolean;
    moved: boolean;
    startClientX: number;
    startClientY: number;
    startTx: number;
    startTy: number;
  }>({
    active: false,
    moved: false,
    startClientX: 0,
    startClientY: 0,
    startTx: 0,
    startTy: 0,
  });

  // Reset viewport smoothly when graph dataset changes
  const graphSignature = useMemo(
    () => `${nodes.length}:${nodes[0]?.id ?? ""}:${focalNodeId ?? ""}`,
    [nodes, focalNodeId]
  );
  useEffect(() => {
    setAnimateTransition(true);
    setView({ scale: 1, tx: 0, ty: 0 });
  }, [graphSignature]);

  const positionedNodes: PositionedNode[] = useMemo(() => {
    const pos = computeStaticLayout(nodes, edges, layoutAnchor);
    return nodes.map((n) => {
      const coords = pos.get(n.id) || { x: WIDTH / 2, y: HEIGHT / 2 };
      return { ...n, x: coords.x, y: coords.y };
    });
  }, [nodes, edges, layoutAnchor]);

  const nodeById = useMemo(() => {
    const map = new Map<string, PositionedNode>();
    positionedNodes.forEach((n) => map.set(n.id, n));
    return map;
  }, [positionedNodes]);

  const clientToSvgPoint = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return { x: WIDTH / 2, y: HEIGHT / 2 };
    const rect = svg.getBoundingClientRect();
    const scaleX = WIDTH / Math.max(rect.width, 1);
    const scaleY = HEIGHT / Math.max(rect.height, 1);
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY,
    };
  };

  const zoomAtPoint = (nextScaleRaw: number, focalX: number, focalY: number, smooth: boolean) => {
    setAnimateTransition(smooth);
    setView((prev) => {
      const nextScale = Math.max(MIN_SCALE, Math.min(MAX_SCALE, nextScaleRaw));
      const factor = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: focalX - (focalX - prev.tx) * factor,
        ty: focalY - (focalY - prev.ty) * factor,
      };
    });
  };

  const handleWheel = (e: React.WheelEvent<SVGSVGElement>) => {
    e.preventDefault();
    const pt = clientToSvgPoint(e.clientX, e.clientY);
    const zoomFactor = Math.exp(-e.deltaY * 0.0014);
    zoomAtPoint(view.scale * zoomFactor, pt.x, pt.y, false);
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.button !== 0) return;
    setAnimateTransition(false);
    dragStateRef.current = {
      active: true,
      moved: false,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startTx: view.tx,
      startTy: view.ty,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const drag = dragStateRef.current;
    if (!drag.active) return;

    const dxPx = e.clientX - drag.startClientX;
    const dyPx = e.clientY - drag.startClientY;
    if (!drag.moved && Math.hypot(dxPx, dyPx) > 4) {
      drag.moved = true;
      setIsDragging(true);
    }
    if (!drag.moved) return;

    const svg = svgRef.current;
    const rect = svg?.getBoundingClientRect();
    const scaleX = WIDTH / Math.max(rect?.width ?? WIDTH, 1);
    const scaleY = HEIGHT / Math.max(rect?.height ?? HEIGHT, 1);

    setView((prev) => ({
      ...prev,
      tx: drag.startTx + dxPx * scaleX,
      ty: drag.startTy + dyPx * scaleY,
    }));
  };

  const endPointerDrag = () => {
    dragStateRef.current.active = false;
    setIsDragging(false);
  };

  const activeFocusId = hoveredNodeId || selectedNodeId;
  const showAllEdgePills = edges.length <= 24;

  return (
    <div className="rounded-2xl overflow-hidden border border-slate-200/90 bg-white/90 backdrop-blur-sm shadow-[0_2px_14px_-4px_rgba(15,41,46,0.06)] select-none flex flex-col">
      <div className="relative w-full h-[400px] sm:h-[470px] lg:h-[540px]">
        {/* Floating Zoom & Pan Toolbar */}
        {nodes.length > 0 && (
          <div className="absolute top-3 right-3 z-10 flex items-center gap-1 rounded-xl bg-white/90 backdrop-blur-md border border-[#0A4F55]/15 shadow-sm px-1.5 py-1 text-xs">
            <button
              type="button"
              onClick={() => zoomAtPoint(view.scale * 1.25, WIDTH / 2, HEIGHT / 2, true)}
              title="Zoom in"
              className="p-1.5 rounded-lg text-[#0A4F55] hover:bg-[#0A4F55]/10 transition"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <span className="px-1.5 font-mono text-[11px] font-semibold text-[#0F292E] tabular-nums min-w-[44px] text-center">
              {Math.round(view.scale * 100)}%
            </span>
            <button
              type="button"
              onClick={() => zoomAtPoint(view.scale / 1.25, WIDTH / 2, HEIGHT / 2, true)}
              title="Zoom out"
              className="p-1.5 rounded-lg text-[#0A4F55] hover:bg-[#0A4F55]/10 transition"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <div className="w-px h-4 bg-[#0A4F55]/15 mx-0.5" />
            <button
              type="button"
              onClick={() => {
                setAnimateTransition(true);
                setView({ scale: 1, tx: 0, ty: 0 });
              }}
              title="Reset zoom and center view"
              className="px-2 py-1 rounded-lg text-[11px] font-medium text-[#0A4F55] hover:bg-[#0A4F55]/10 inline-flex items-center gap-1 transition"
            >
              <Maximize2 className="w-3 h-3" /> Fit
            </button>
          </div>
        )}

        {/* Subtle Interaction Hint */}
        {nodes.length > 0 && (
          <div className="pointer-events-none absolute bottom-3 left-3 z-10 rounded-lg bg-white/80 backdrop-blur-xs border border-[#0A4F55]/10 px-2.5 py-1 text-[10.5px] text-[#0F292E]/65">
            Scroll to zoom · Drag canvas to pan · Click account node to inspect
          </div>
        )}

        {nodes.length === 0 ? (
          <div className="w-full h-full flex items-center justify-center text-sm text-[#0F292E]/50 px-4 text-center">
            No matching bank accounts in the graph. Try another account ID or clear the search filter.
          </div>
        ) : (
          <svg
            ref={svgRef}
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            className={`w-full h-full touch-none ${isDragging ? "cursor-grabbing" : "cursor-grab"}`}
            onWheel={handleWheel}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={endPointerDrag}
            onPointerLeave={endPointerDrag}
            onDoubleClick={() => {
              setAnimateTransition(true);
              setView({ scale: 1, tx: 0, ty: 0 });
            }}
          >
            <defs>
              <pattern id="finintel-dots" width="24" height="24" patternUnits="userSpaceOnUse">
                <circle cx="1.5" cy="1.5" r="0.8" fill="#0A4F55" fillOpacity="0.06" />
              </pattern>
              <filter id="node-shadow" x="-30%" y="-30%" width="160%" height="160%">
                <feDropShadow dx="0" dy="2" stdDeviation="3" floodColor="#0F292E" floodOpacity="0.09" />
              </filter>
              <marker id="arrow-flow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0.5 L6.5,3.5 L0,6.5 Z" fill="#3D6F74" />
              </marker>
              <marker id="arrow-alert" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
                <path d="M0,0.5 L6.5,3.5 L0,6.5 Z" fill="#DC2626" />
              </marker>
            </defs>

            <rect width={WIDTH} height={HEIGHT} fill="url(#finintel-dots)" />

            <g
              style={{
                transform: `translate(${view.tx}px, ${view.ty}px) scale(${view.scale})`,
                transformOrigin: "0 0",
                transition: animateTransition ? "transform 220ms cubic-bezier(0.22, 1, 0.36, 1)" : "none",
              }}
            >
              {/* Curved directed edges */}
              {edges.map((edge, idx) => {
                const src = nodeById.get(edge.source);
                const dst = nodeById.get(edge.target);
                if (!src || !dst) return null;

                const isCycle = edge.in_cycle;
                const isSuspicious = edge.is_suspicious || isCycle;
                const isConnected =
                  !activeFocusId ||
                  edge.source === activeFocusId ||
                  edge.target === activeFocusId;
                const dimEdge = activeFocusId !== null && !isConnected;

                if (src.id === dst.id) {
                  const loopR = 26;
                  return (
                    <g
                      key={edge.id}
                      style={{
                        opacity: dimEdge ? 0.2 : 1,
                        pointerEvents: "none",
                        transition: "opacity 180ms ease",
                      }}
                    >
                      <path
                        d={`M ${src.x - 10} ${src.y - 20} C ${src.x - loopR} ${src.y - 54}, ${src.x + loopR} ${src.y - 54}, ${src.x + 10} ${src.y - 20}`}
                        fill="none"
                        stroke={isSuspicious ? "#DC2626" : "#3D6F74"}
                        strokeWidth={1.6}
                        strokeDasharray={isCycle ? "5 4" : undefined}
                      />
                    </g>
                  );
                }

                const mx = (src.x + dst.x) / 2;
                const my = (src.y + dst.y) / 2;
                const dx = dst.x - src.x;
                const dy = dst.y - src.y;
                const len = Math.max(1, Math.hypot(dx, dy));
                const curveDir = idx % 2 === 0 ? 1 : -1;
                const curveOffset = curveDir * Math.min(42, len * 0.16);
                const cx = mx - (dy / len) * curveOffset;
                const cy = my + (dx / len) * curveOffset;

                const dstR = dst.risk_category === "LOW" && !dst.is_intermediary ? 24 : 27;
                const endDist = Math.max(1, Math.hypot(dst.x - cx, dst.y - cy));
                const tx = dst.x - ((dst.x - cx) / endDist) * dstR;
                const ty = dst.y - ((dst.y - cy) / endDist) * dstR;

                const srcR = src.risk_category === "LOW" && !src.is_intermediary ? 24 : 27;
                const startDist = Math.max(1, Math.hypot(cx - src.x, cy - src.y));
                const sx = src.x + ((cx - src.x) / startDist) * srcR;
                const sy = src.y + ((cy - src.y) / startDist) * srcR;

                const labelX = 0.25 * sx + 0.5 * cx + 0.25 * tx;
                const labelY = 0.25 * sy + 0.5 * cy + 0.25 * ty;

                const showPill =
                  showAllEdgePills ||
                  view.scale >= 1.35 ||
                  isSuspicious ||
                  (activeFocusId !== null && isConnected);
                const pillText = isCycle
                  ? `⟳ Circular · ${formatUSD(edge.amount)}`
                  : formatUSD(edge.amount);
                const pillWidth = Math.max(58, pillText.length * 6.4 + 18);

                return (
                  <g
                    key={edge.id}
                    style={{
                      opacity: dimEdge ? 0.18 : 1,
                      pointerEvents: "none",
                      transition: "opacity 180ms ease",
                    }}
                  >
                    <path
                      d={`M ${sx} ${sy} Q ${cx} ${cy} ${tx} ${ty}`}
                      fill="none"
                      stroke={isSuspicious ? "#DC2626" : "#3D6F74"}
                      strokeWidth={isConnected && activeFocusId ? 2.2 : isSuspicious ? 1.9 : 1.55}
                      strokeDasharray={isCycle ? "6 4" : undefined}
                      markerEnd={isSuspicious ? "url(#arrow-alert)" : "url(#arrow-flow)"}
                    />

                    {showPill && (
                      <g transform={`translate(${labelX}, ${labelY})`}>
                        <rect
                          x={-pillWidth / 2}
                          y={-11}
                          width={pillWidth}
                          height={22}
                          rx={8}
                          fill={isSuspicious ? "#FEE2E2" : "#F8FAFC"}
                          stroke={isSuspicious ? "#FCA5A5" : "#CBD5E1"}
                          strokeWidth={1}
                        />
                        <text
                          textAnchor="middle"
                          dominantBaseline="central"
                          fill={isSuspicious ? "#B91C1C" : "#0F292E"}
                          fontSize="10.5"
                          fontWeight="600"
                          className="tabular-nums"
                        >
                          {pillText}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}

              {/* Account nodes */}
              {positionedNodes.map((node) => {
                const isSelected = node.id === selectedNodeId;
                const isHovered = node.id === hoveredNodeId;
                const isHigh = node.risk_category === "HIGH" || node.in_cycle;
                const isMed = !isHigh && (node.risk_category === "MEDIUM" || node.is_intermediary);

                const palette = isHigh
                  ? {
                      fill: "#FEE2E2",
                      stroke: "#DC2626",
                      halo: "#FECACA",
                      icon: "#991B1B",
                      badge: "#991B1B",
                    }
                  : isMed
                  ? {
                      fill: "#FEF3C7",
                      stroke: "#D97706",
                      halo: "#FDE68A",
                      icon: "#D97706",
                      badge: "#991B1B",
                    }
                  : {
                      fill: "#EBF5F5",
                      stroke: "#487C81",
                      halo: "#CCFBF1",
                      icon: "#0A4F55",
                      badge: "#487C81",
                    };

                const r = isHigh || isMed || node.id === layoutAnchor ? 24 : 21;
                const badgeCount = node.alert_count > 0 ? node.alert_count : node.degree;
                const labelWidth = Math.max(94, node.id.length * 6.8 + 20);
                const isPerson = node.role === "PERSON" && !node.is_intermediary && !node.in_cycle;

                return (
                  <g
                    key={node.id}
                    transform={`translate(${node.x}, ${node.y}) scale(${isHovered && !isDragging ? 1.07 : 1})`}
                    style={{ transition: "transform 150ms ease" }}
                    className="cursor-pointer"
                    onMouseEnter={() => setHoveredNodeId(node.id)}
                    onMouseLeave={() => setHoveredNodeId((prev) => (prev === node.id ? null : prev))}
                    onClick={(e) => {
                      e.stopPropagation();
                      if (dragStateRef.current.moved) return;
                      onSelectNode(node);
                    }}
                  >
                    {(isSelected || isHovered || isHigh || isMed) && (
                      <circle
                        r={r + (isSelected || isHovered ? 6 : 4)}
                        fill={palette.halo}
                        fillOpacity={isSelected ? 0.45 : 0.35}
                        stroke={isSelected ? "#0A4F55" : "none"}
                        strokeWidth={isSelected ? 2 : 0}
                      />
                    )}

                    <circle
                      r={r}
                      fill={palette.fill}
                      stroke={palette.stroke}
                      strokeWidth={isSelected ? 2.6 : 2}
                      filter="url(#node-shadow)"
                    />

                    {isPerson ? (
                      <g transform="translate(-9, -9) scale(0.75)" fill={palette.icon}>
                        <path d="M12 12c2.7 0 5-2.3 5-5s-2.3-5-5-5-5 2.3-5 5 2.3 5 5 5zm0 2c-3.3 0-10 1.7-10 5v3h20v-3c0-3.3-6.7-5-10-5z" />
                      </g>
                    ) : (
                      <g transform="translate(-10, -10) scale(0.84)" fill={palette.icon}>
                        <path d="M12 2L2 7v2h20V7L12 2zm-7 9v7H3v2h18v-2h-2v-7h-2v7h-3v-7h-2v7h-3v-7H7v7H5v-7H5z" />
                      </g>
                    )}

                    {badgeCount > 0 && (
                      <g transform={`translate(${r * 0.72}, ${-r * 0.72})`}>
                        <circle r={9} fill={palette.badge} stroke="#FFFFFF" strokeWidth={1.8} />
                        <text
                          textAnchor="middle"
                          dominantBaseline="central"
                          fill="#FFFFFF"
                          fontSize="9"
                          fontWeight="700"
                        >
                          {badgeCount > 99 ? "99" : badgeCount}
                        </text>
                      </g>
                    )}

                    <g transform={`translate(0, ${r + 18})`} filter="url(#node-shadow)">
                      <rect
                        x={-labelWidth / 2}
                        y={-12}
                        width={labelWidth}
                        height={24}
                        rx={8}
                        fill="#FFFFFF"
                        stroke={isSelected || isHovered ? "#0A4F55" : "#D6E2E4"}
                        strokeWidth={isSelected ? 1.5 : 1}
                      />
                      <text
                        textAnchor="middle"
                        dominantBaseline="central"
                        fill="#0F292E"
                        fontSize="10.5"
                        fontWeight="600"
                      >
                        {node.id}
                      </text>
                    </g>
                  </g>
                );
              })}
            </g>
          </svg>
        )}
      </div>

      {/* Dedicated Non-Overlapping Legend Footer */}
      <div className="px-4 py-2.5 border-t border-slate-200/80 bg-slate-50/80 flex flex-wrap items-center justify-center sm:justify-between gap-x-5 gap-y-2 text-[11px] text-[#0F292E]/80">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
          <span className="inline-flex items-center gap-2">
            <span className="w-3.5 h-3.5 rounded-full bg-[#FEE2E2] border-[1.8px] border-[#DC2626] inline-block" />
            High Risk
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-3.5 h-3.5 rounded-full bg-[#FEF3C7] border-[1.8px] border-[#D97706] inline-block" />
            Medium Risk
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-3.5 h-3.5 rounded-full bg-[#EBF5F5] border-[1.8px] border-[#487C81] inline-block" />
            Low Risk
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
          <span className="inline-flex items-center gap-2">
            <svg width="26" height="10" viewBox="0 0 26 10" aria-hidden="true">
              <line x1="0" y1="5" x2="20" y2="5" stroke="#3D6F74" strokeWidth="1.8" />
              <path d="M19 1.5 L25 5 L19 8.5 Z" fill="#3D6F74" />
            </svg>
            Money Flow (Shorter = Higher Fraud Score)
          </span>
          <span className="inline-flex items-center gap-2">
            <svg width="26" height="10" viewBox="0 0 26 10" aria-hidden="true">
              <line
                x1="0"
                y1="5"
                x2="20"
                y2="5"
                stroke="#DC2626"
                strokeWidth="1.8"
                strokeDasharray="4 2.5"
              />
              <path d="M19 1.5 L25 5 L19 8.5 Z" fill="#DC2626" />
            </svg>
            Detected Pattern (Circular)
          </span>
        </div>
      </div>
    </div>
  );
};
