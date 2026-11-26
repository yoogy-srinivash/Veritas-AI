export interface TokenEvidence {
  token: string;
  word_index?: number | null;
  prob: number;
}

export interface AnalyzeResponse {
  verdict: "REAL" | "FAKE" | "UNCERTAIN";
  uncertainty_reasons: string[];
  manipulation_score_calibrated: number | null;
  manipulation_score_raw: number | null;
  manipulation_types: Record<string, number> | null;
  synthetic_score_calibrated: number | null;
  synthetic_score_raw: number | null;
  consistency_score_calibrated: number | null;
  consistency_score_raw: number | null;
  bbox_evidence: [number, number, number, number] | null;
  token_evidence: TokenEvidence[] | null;
  consistency_applicable?: boolean;
  localization_applicable?: boolean;
  raw_bbox_evidence?: [number, number, number, number] | null;
  explanation: string;
  processing_time_ms: number;
  model_availability: Record<string, string>;
  sample_id: string | null;
  image_dimensions?: { width: number; height: number };
  caption?: string;
}

export type Tone = "real" | "fake" | "uncertain" | "neutral";

export interface DetectorRowModel {
  id: "manipulation" | "synthetic" | "consistency";
  title: string;
  statusLabel: string;
  scoreLabel: string | null;
  barPercent: number | null;
  tone: Tone;
  isPrimaryFinding: boolean;
  summary: string;
}

export interface ResultPresentation {
  headline: string;
  qualification: string;
  whyItMatters: string;
  whatRemainsUncertain: string | null;
  nextStep: string;
  detectors: DetectorRowModel[];
}

function pct(val: number): string {
  return `${Math.round(val * 100)}%`;
}

function buildHeadline(r: AnalyzeResponse): string {
  const exp = r.explanation.toLowerCase();
  const syn = r.synthetic_score_calibrated;
  const cons = r.consistency_score_calibrated;
  const consApp = r.consistency_applicable !== false;

  if (r.verdict === "REAL") {
    if (syn !== null && syn >= 0.75) {
      return "Disclosed AI-generated image with no deceptive edits";
    }
    return "No significant manipulation or contextual mismatch detected";
  }

  if (r.verdict === "FAKE") {
    if (r.localization_applicable !== false && r.manipulation_types) {
      const entries = Object.entries(r.manipulation_types).sort((a, b) => b[1] - a[1]);
      if (entries.length > 0 && entries[0][1] >= 0.6) {
        const label = entries[0][0]
          .replace(/_/g, " ")
          .replace(/&/g, " and ")
          .replace("swap", "replacement")
          .replace("attribute", "attribute edit");
        return `Strong evidence of ${label}`;
      }
    }
    return "Strong evidence of digital manipulation";
  }

  if (exp.includes("contradictory")) {
    return "Conflicting claims in the accompanying caption";
  }
  if (syn !== null && syn >= 0.75 && consApp && cons !== null && cons >= 0.55) {
    return "Likely AI-generated image with mismatched caption";
  }
  if (syn !== null && syn >= 0.75 && !consApp) {
    return "Likely AI-generated image (disclosed as synthetic)";
  }
  if (syn !== null && syn >= 0.75) {
    return "Likely AI-generated content without clear disclosure";
  }
  if (consApp && cons !== null && cons >= 0.55) {
    return "Possible out-of-context image and caption mismatch";
  }
  return "Inconclusive manipulation evidence — manual review recommended";
}

function buildQualification(r: AnalyzeResponse): string {
  if (r.verdict === "REAL") {
    return "Indicates no automated tampering signals were detected; does not independently verify real-world factual truth.";
  }
  if (r.verdict === "FAKE") {
    return "Reflects strong automated tampering signals; verify highlighted evidence against trusted original sources.";
  }
  return "Automated detectors found mixed, out-of-scope, or potentially misleading signals that require human review.";
}

function buildDetectorRows(r: AnalyzeResponse): DetectorRowModel[] {
  const manip = r.manipulation_score_calibrated;
  const syn = r.synthetic_score_calibrated;
  const cons = r.consistency_score_calibrated;
  const consApp = r.consistency_applicable !== false;
  const locApp = r.localization_applicable !== false;

  const strongSyn = syn !== null && syn >= 0.75;
  const strongMismatch = consApp && cons !== null && cons >= 0.55;

  // 1. Visual and textual manipulation
  let manipRow: DetectorRowModel;
  if (manip === null || r.model_availability?.hammer !== "available") {
    manipRow = {
      id: "manipulation",
      title: "Visual & Textual Manipulation",
      statusLabel: "Unavailable",
      scoreLabel: null,
      barPercent: null,
      tone: "neutral",
      isPrimaryFinding: false,
      summary: "The manipulation detector could not run on this input.",
    };
  } else if (manip < 0.3) {
    manipRow = {
      id: "manipulation",
      title: "Visual & Textual Manipulation",
      statusLabel: "Low Risk",
      scoreLabel: `Tampering signal: ${pct(manip)}`,
      barPercent: Math.round(manip * 100),
      tone: "real",
      isPrimaryFinding: r.verdict === "REAL" && !strongSyn,
      summary: "No localized face edits or altered caption words were detected.",
    };
  } else if (manip >= 0.74 && r.verdict === "FAKE") {
    manipRow = {
      id: "manipulation",
      title: "Visual & Textual Manipulation",
      statusLabel: "Strong Signal",
      scoreLabel: `Tampering signal: ${pct(manip)}`,
      barPercent: Math.round(manip * 100),
      tone: "fake",
      isPrimaryFinding: true,
      summary: "Detected localized tampering in the image, caption, or both.",
    };
  } else {
    manipRow = {
      id: "manipulation",
      title: "Visual & Textual Manipulation",
      statusLabel: locApp ? "Inconclusive" : "Out of Scope / Inconclusive",
      scoreLabel: locApp ? `Inconclusive (${pct(manip)})` : null,
      barPercent: null,
      tone: "uncertain",
      isPrimaryFinding: r.verdict === "UNCERTAIN" && !strongSyn && !strongMismatch,
      summary: locApp
        ? "Signals fall in an uncertain range and do not confirm tampering or authenticity."
        : "Localized human-news edit checks are unreliable on fully synthetic scenes.",
    };
  }

  // 2. AI-generated origin
  let synRow: DetectorRowModel;
  if (syn === null || r.model_availability?.a6_syn !== "available") {
    synRow = {
      id: "synthetic",
      title: "AI-Generated Origin",
      statusLabel: "Unavailable",
      scoreLabel: null,
      barPercent: null,
      tone: "neutral",
      isPrimaryFinding: false,
      summary: "The AI-origin detector could not run on this image.",
    };
  } else if (syn >= 0.75) {
    const disclosed =
      r.explanation.toLowerCase().includes("disclosed") ||
      r.uncertainty_reasons.some((u) => u.toLowerCase().includes("disclosed"));
    synRow = {
      id: "synthetic",
      title: "AI-Generated Origin",
      statusLabel: disclosed ? "Likely AI (Disclosed)" : "Likely AI-Generated",
      scoreLabel: `AI-origin signal: ${pct(syn)}`,
      barPercent: Math.round(syn * 100),
      tone: disclosed ? "neutral" : "uncertain",
      isPrimaryFinding: strongSyn && r.verdict !== "FAKE",
      summary: disclosed
        ? "The image appears AI-generated, which aligns with the caption's disclosure."
        : "Strong signs of AI generation; synthetic origin alone does not prove deception.",
    };
  } else if (syn >= 0.25) {
    synRow = {
      id: "synthetic",
      title: "AI-Generated Origin",
      statusLabel: "Inconclusive",
      scoreLabel: `Inconclusive (${pct(syn)})`,
      barPercent: null,
      tone: "uncertain",
      isPrimaryFinding: false,
      summary: "AI-origin signals are mixed and cannot confirm whether the image is synthetic.",
    };
  } else {
    synRow = {
      id: "synthetic",
      title: "AI-Generated Origin",
      statusLabel: "Likely Natural Photo",
      scoreLabel: `AI-origin signal: ${pct(syn)}`,
      barPercent: Math.round(syn * 100),
      tone: "real",
      isPrimaryFinding: false,
      summary: "Image characteristics resemble a natural camera photograph rather than AI art.",
    };
  }

  // 3. Image-caption consistency
  let consRow: DetectorRowModel;
  if (!consApp) {
    consRow = {
      id: "consistency",
      title: "Image-Caption Consistency",
      statusLabel: "Not Applicable",
      scoreLabel: null,
      barPercent: null,
      tone: "neutral",
      isPrimaryFinding: false,
      summary: "Caption only states how the image was made, not what is shown in the scene.",
    };
  } else if (cons === null || r.model_availability?.c0_cosine !== "available") {
    consRow = {
      id: "consistency",
      title: "Image-Caption Consistency",
      statusLabel: "Unavailable",
      scoreLabel: null,
      barPercent: null,
      tone: "neutral",
      isPrimaryFinding: false,
      summary: "The image-caption consistency check could not run.",
    };
  } else if (cons >= 0.55) {
    consRow = {
      id: "consistency",
      title: "Image-Caption Consistency",
      statusLabel: "Possible Mismatch",
      scoreLabel: `Mismatch risk: ${pct(cons)}`,
      barPercent: Math.round(cons * 100),
      tone: "uncertain",
      isPrimaryFinding: strongMismatch && !strongSyn && r.verdict !== "FAKE",
      summary: "The caption may describe a different event or subject than what appears in the image.",
    };
  } else {
    consRow = {
      id: "consistency",
      title: "Image-Caption Consistency",
      statusLabel: "Consistent",
      scoreLabel: `Mismatch risk: ${pct(cons)}`,
      barPercent: Math.round(cons * 100),
      tone: "real",
      isPrimaryFinding: false,
      summary: "The visual scene aligns with the accompanying caption.",
    };
  }

  return [manipRow, synRow, consRow];
}

export function buildResultPresentation(r: AnalyzeResponse): ResultPresentation {
  const headline = buildHeadline(r);
  const qualification = buildQualification(r);
  const detectors = buildDetectorRows(r);

  let whyItMatters: string;
  if (r.verdict === "REAL") {
    whyItMatters =
      r.synthetic_score_calibrated !== null && r.synthetic_score_calibrated >= 0.75
        ? "Transparently labeled AI artwork is not deceptive by itself, and no tampering was found."
        : "No automated signs of tampering or out-of-context captioning were found in this pair.";
  } else if (r.verdict === "FAKE") {
    whyItMatters =
      "Localized edits in an image or caption can alter who appears in a photo or change what a claim reports.";
  } else {
    whyItMatters =
      "Mixed, undisclosed synthetic, or out-of-context signals mean an automated authentic or fake label would be unreliable.";
  }

  const normExp = r.explanation.toLowerCase();
  const uniqueReasons = r.uncertainty_reasons.filter((reason) => {
    const normReason = reason.toLowerCase().trim();
    return normReason.length > 0 && !normExp.includes(normReason.slice(0, 32));
  });

  const whatRemainsUncertain =
    uniqueReasons.length > 0
      ? uniqueReasons.join(" ")
      : r.verdict === "REAL"
        ? "Factual accuracy, original publisher credibility, and off-platform context are outside automated image-caption checks."
        : r.verdict === "FAKE"
          ? "Automated forensics is not absolute proof; heavy compression or lighting artifacts can occasionally resemble edits."
          : null;

  let nextStep: string;
  if (r.verdict === "REAL") {
    nextStep =
      "Treat as likely unmanipulated, and verify the original publisher for high-stakes claims.";
  } else if (r.verdict === "FAKE") {
    nextStep =
      "Inspect the highlighted image region or caption words on the left, and cross-check with trusted original sources.";
  } else {
    nextStep =
      "Review manually: verify the original source, run a reverse-image search, and check whether the caption matches the event.";
  }

  return {
    headline,
    qualification,
    whyItMatters,
    whatRemainsUncertain,
    nextStep,
    detectors,
  };
}
