export const PREDICTION_UNAVAILABLE_MESSAGE =
  "AI prediction is temporarily unavailable. Please try again later. If you have health concerns, consult a qualified healthcare professional.";

export interface PredictionItem {
  disease: string;
  confidence?: number;
  severity?: string;
  emergency_warning?: string | null;
  specialist?: string;
  description?: string;
  precautions?: string[];
}

export type ClientPredictionOutcome =
  | {
      status: "follow_up";
      followUpQuestion: string;
    }
  | {
      status: "success";
      predictions: unknown;
      aiResults: {
        predictions: PredictionItem[];
        disclaimer?: string;
        model_used?: string;
        [key: string]: unknown;
      };
      primaryDisease: string;
    }
  | {
      status: "unavailable";
      message: string;
    };

/**
 * Filters raw prediction items down to entries that specify a non-empty disease name.
 */
export function getValidPredictions(predictions: unknown): PredictionItem[] {
  if (!Array.isArray(predictions)) {
    return [];
  }

  return predictions.filter((item): item is PredictionItem => {
    if (!item || typeof item !== "object") {
      return false;
    }
    const candidate = item as Record<string, unknown>;
    return typeof candidate.disease === "string" && candidate.disease.trim().length > 0;
  });
}

/**
 * Determines whether the FastAPI `/predict` payload represents an unavailable or empty result.
 */
export function isBackendPredictionUnavailable(payload: unknown): boolean {
  if (!payload || typeof payload !== "object") {
    return true;
  }

  const data = payload as Record<string, unknown>;
  if (data.success !== true) {
    return true;
  }

  if (data.model_used === "Unavailable") {
    return true;
  }

  if (data.follow_up_required) {
    return typeof data.follow_up_question !== "string" || data.follow_up_question.trim().length === 0;
  }

  return getValidPredictions(data.predictions).length === 0;
}

/**
 * Normalizes `/api/predict` responses into safe client UI states without fabricating results.
 */
export function parseClientPredictionResponse(ok: boolean, data: unknown): ClientPredictionOutcome {
  if (!ok || !data || typeof data !== "object") {
    return { status: "unavailable", message: PREDICTION_UNAVAILABLE_MESSAGE };
  }

  const payload = data as Record<string, unknown>;
  const aiResultsRaw =
    payload.aiResults && typeof payload.aiResults === "object"
      ? (payload.aiResults as Record<string, unknown>)
      : null;

  if (
    payload.success !== true ||
    payload.unavailable === true ||
    payload.model_used === "Unavailable" ||
    aiResultsRaw?.model_used === "Unavailable"
  ) {
    return { status: "unavailable", message: PREDICTION_UNAVAILABLE_MESSAGE };
  }

  if (payload.follow_up_required) {
    if (typeof payload.follow_up_question === "string" && payload.follow_up_question.trim().length > 0) {
      return {
        status: "follow_up",
        followUpQuestion: payload.follow_up_question,
      };
    }
    return { status: "unavailable", message: PREDICTION_UNAVAILABLE_MESSAGE };
  }

  if (Array.isArray(payload.predictions) && getValidPredictions(payload.predictions).length === 0) {
    return { status: "unavailable", message: PREDICTION_UNAVAILABLE_MESSAGE };
  }

  const aiPredictions = getValidPredictions(aiResultsRaw?.predictions);
  if (aiPredictions.length > 0 && aiResultsRaw) {
    return {
      status: "success",
      predictions: payload.predictions,
      aiResults: {
        ...aiResultsRaw,
        predictions: aiPredictions,
      },
      primaryDisease: aiPredictions[0].disease,
    };
  }

  const directPredictions = getValidPredictions(payload.predictions);
  if (directPredictions.length > 0 && !aiResultsRaw) {
    return {
      status: "success",
      predictions: payload.predictions,
      aiResults: {
        predictions: directPredictions,
        disclaimer: typeof payload.disclaimer === "string" ? payload.disclaimer : undefined,
        model_used: typeof payload.model_used === "string" ? payload.model_used : undefined,
      },
      primaryDisease: directPredictions[0].disease,
    };
  }

  return { status: "unavailable", message: PREDICTION_UNAVAILABLE_MESSAGE };
}
