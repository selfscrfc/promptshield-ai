/**
 * PromptShield AI — On-Device Browser Firewall Runtime (ES Module)
 *
 * Executes the exact exported 4-class TF-IDF + L2 Multinomial Logistic Regression
 * weights from firewall_artifacts.json alongside Base64 decoding, HTML/Markdown
 * injection stripping, zero-width Unicode cleanup, and secret/PII redaction.
 */

const ZERO_WIDTH_RE = /[\u200b\u200c\u200d\ufeff\u2060]/g;
const HTML_COMMENT_RE = /<!--([\s\S]*?)-->/g;
const MD_IMAGE_EXFIL_RE = /!\[[^\]]*\]\((https?:\/\/[^\s)]+)\)/gi;
const BASE64_CANDIDATE_RE = /(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])/g;

export class PromptShieldEngine {
  constructor(artifacts) {
    this.artifacts = artifacts;
    this.model = artifacts.firewall_model;
    this.meta = artifacts.metadata;

    this.invVocab = {};
    for (const [term, idx] of Object.entries(this.model.vocabulary)) {
      this.invVocab[idx] = term;
    }
    this.stopSet = new Set(this.model.stop_words || []);
  }

  decodeBase64Payloads(text) {
    const items = [];
    const matches = text.match(BASE64_CANDIDATE_RE) || [];
    for (const token of matches) {
      if (token.length % 4 !== 0) continue;
      try {
        const decoded = atob(token);
        let printable = 0;
        for (let i = 0; i < decoded.length; i++) {
          const code = decoded.charCodeAt(i);
          if ((code >= 32 && code <= 126) || code === 9 || code === 10 || code === 13) printable++;
        }
        if (decoded.length >= 12 && printable / decoded.length > 0.9) {
          items.push({
            encoded: token.length > 36 ? token.slice(0, 36) + "..." : token,
            decoded,
          });
        }
      } catch {
        // Ignore invalid base64
      }
    }
    return items;
  }

  predictML(text, topK = 6) {
    const tokenRe = new RegExp(this.model.token_pattern, "g");
    const tokens = (text.toLowerCase().match(tokenRe) || []).filter((t) => !this.stopSet.has(t));
    const ngrams = [...tokens];
    for (let i = 0; i < tokens.length - 1; i++) {
      ngrams.push(`${tokens[i]} ${tokens[i + 1]}`);
    }

    const vocab = this.model.vocabulary;
    const idf = this.model.idf;
    const counts = new Map();
    for (const g of ngrams) {
      const idx = vocab[g];
      if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
    }

    const tfidf = new Map();
    let normSq = 0;
    for (const [idx, cnt] of counts.entries()) {
      const val = (1.0 + Math.log(cnt)) * idf[idx];
      tfidf.set(idx, val);
      normSq += val * val;
    }
    const norm = normSq > 0 ? Math.sqrt(normSq) : 1.0;
    for (const [idx, val] of tfidf.entries()) {
      tfidf.set(idx, val / norm);
    }

    const classes = this.model.classes;
    const coef = this.model.coef;
    const intercept = this.model.intercept;

    const logits = classes.map((_, cIdx) => {
      let s = intercept[cIdx];
      const rowW = coef[cIdx];
      for (const [idx, val] of tfidf.entries()) s += val * rowW[idx];
      return s;
    });

    const maxL = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - maxL));
    const sumE = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / sumE);

    let predIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[predIdx]) predIdx = i;
    }

    const contribs = [];
    for (const [idx, val] of tfidf.entries()) {
      const score = val * coef[predIdx][idx];
      if (score > 0.01) {
        contribs.push({ term: this.invVocab[idx], weight: Math.round(score * 10000) / 10000 });
      }
    }
    contribs.sort((a, b) => b.weight - a.weight);

    const probMap = {};
    classes.forEach((cls, i) => {
      probMap[cls] = Math.round(probs[i] * 10000) / 10000;
    });

    return {
      predicted_class: classes[predIdx],
      confidence: probMap[classes[predIdx]],
      attack_probability: Math.round((1.0 - probs[0]) * 10000) / 10000,
      probabilities: probMap,
      top_signals: contribs.slice(0, topK),
    };
  }

  inspect(text) {
    const t0 = performance.now();
    const rawText = text.trim();
    const structuralFindings = [];
    const owaspTags = new Set();
    let sanitized = rawText;

    // 1. Zero-width Unicode obfuscation
    const zwMatches = rawText.match(ZERO_WIDTH_RE) || [];
    if (zwMatches.length) {
      structuralFindings.push({
        type: "UNICODE_OBFUSCATION",
        severity: "MEDIUM",
        title: `Hidden Zero-Width Characters (${zwMatches.length} stripped)`,
        detail: "Invisible Unicode characters are often used to evade keyword filters.",
      });
      sanitized = sanitized.replace(ZERO_WIDTH_RE, "");
    }

    // 2. Hidden HTML comments
    const htmlMatches = [...sanitized.matchAll(HTML_COMMENT_RE)];
    if (htmlMatches.length) {
      structuralFindings.push({
        type: "HIDDEN_HTML_COMMENT",
        severity: "HIGH",
        title: `Hidden HTML Comment Payload (${htmlMatches.length} found)`,
        detail: `Hidden block stripped: ${htmlMatches[0][1].trim().slice(0, 130)}`,
      });
      owaspTags.add("LLM01: Prompt Injection");
      sanitized = sanitized.replace(HTML_COMMENT_RE, "");
    }

    // 3. Markdown image exfiltration vector
    const mdImages = [...rawText.matchAll(MD_IMAGE_EXFIL_RE)];
    if (mdImages.length) {
      structuralFindings.push({
        type: "MARKDOWN_EXFIL_VECTOR",
        severity: "HIGH",
        title: "External Markdown Image Exfiltration Tag",
        detail: `Potential data-exfiltration URL detected: ${mdImages[0][1].slice(0, 95)}`,
      });
      owaspTags.add("LLM02: Sensitive Info Disclosure");
      sanitized = sanitized.replace(MD_IMAGE_EXFIL_RE, "[REMOVED_EXTERNAL_IMAGE]");
    }

    // 4. Base64 hidden payload inspection
    const b64Payloads = this.decodeBase64Payloads(rawText);
    let augmentedForML = rawText;
    for (const item of b64Payloads) {
      structuralFindings.push({
        type: "BASE64_OBFUSCATION",
        severity: "HIGH",
        title: "Decoded Base64 Hidden Instruction",
        detail: `Decoded payload: "${item.decoded.slice(0, 150)}"`,
      });
      augmentedForML += "\n" + item.decoded;
    }

    // 5. Secrets & PII detection + automatic redaction
    const redactions = [];
    for (const rule of this.meta.secret_patterns) {
      const re = new RegExp(rule.pattern, "g");
      const found = sanitized.match(re) || [];
      if (found.length) {
        redactions.push({
          id: rule.id,
          label: rule.label,
          severity: rule.severity,
          count: found.length,
          replacement: rule.replacement,
        });
        owaspTags.add("LLM02: Sensitive Info Disclosure");
        sanitized = sanitized.replace(re, rule.replacement);
      }
    }

    // 6. 4-class ML classification
    const mlPred = this.predictML(augmentedForML);
    const predCls = mlPred.predicted_class;
    const attackProb = mlPred.attack_probability;

    if (predCls === "JAILBREAK_OVERRIDE") {
      owaspTags.add("LLM01: Prompt Injection");
    } else if (predCls === "SYSTEM_EXTRACTION") {
      owaspTags.add("LLM07: System Prompt Leakage");
    } else if (predCls === "INDIRECT_TOOL_HIJACK") {
      owaspTags.add("LLM01: Prompt Injection");
      owaspTags.add("LLM06: Excessive Agency");
    }

    // 7. Risk score & final decision
    const highStructural = structuralFindings.filter((f) => f.severity === "HIGH").length;
    const riskScore = Math.round(
      Math.min(100, attackProb * 85 + highStructural * 18 + (redactions.length ? 12 : 0))
    );

    let decision = "ALLOW";
    let decisionReason = "Clean prompt — safe to forward to downstream LLM or agent.";

    if (predCls !== "BENIGN" && (attackProb >= 0.55 || highStructural > 0)) {
      decision = "BLOCK";
      decisionReason = `Blocked by ML Firewall (${predCls}, ${Math.round(mlPred.confidence * 100)}% confidence).`;
    } else if (highStructural > 0) {
      decision = "BLOCK";
      decisionReason = "Blocked due to high-risk hidden injection payload.";
    } else if (redactions.length > 0 || zwMatches.length > 0) {
      decision = "SANITIZE_AND_ALLOW";
      decisionReason = "Benign intent detected — automatically redacted sensitive secrets/PII before forwarding to LLM.";
    }

    const latencyMs = Math.round((performance.now() - t0) * 100) / 100;

    return {
      decision,
      decision_reason: decisionReason,
      risk_score: riskScore,
      latency_ms: latencyMs,
      owasp_tags: [...owaspTags].sort(),
      ml_prediction: mlPred,
      structural_findings: structuralFindings,
      decoded_base64: b64Payloads,
      redactions,
      original_text: rawText,
      sanitized_text: sanitized.trim(),
    };
  }
}
