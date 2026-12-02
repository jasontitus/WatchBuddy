import Foundation

/// The Gemini model picked from the iPhone's model menu. The server accepts
/// only these (main.py ALLOWED_MODELS); test_main.py keeps the lists in sync.
enum AIModel: String, CaseIterable, Identifiable {
    case hydrogen = "gemini-4-hydrogen"
    case neon = "gemini-4-neon"
    case carbon = "gemini-4-carbon"

    static let storageKey = "ai_model"
    static let defaultModel: AIModel = .hydrogen

    /// The saved choice. The watch never sets one, so it gets the default.
    static var current: AIModel {
        UserDefaults.standard.string(forKey: storageKey).flatMap(AIModel.init) ?? defaultModel
    }

    var id: String { rawValue }

    var title: String {
        switch self {
        case .hydrogen: return "Fast"
        case .neon: return "Balanced"
        case .carbon: return "Smartest"
        }
    }

    var subtitle: String {
        switch self {
        case .hydrogen: return "Gemini 4 Hydrogen"
        case .neon: return "Gemini 4 Neon"
        case .carbon: return "Gemini 4 Carbon · slower"
        }
    }
}

/// How hard the model thinks before answering: a capped thinking budget.
/// Uncapped thinking isn't offered; Carbon spent up to 95s on a one-line fact.
enum AIEffort: String, CaseIterable, Identifiable {
    case low
    case medium
    case high

    static let storageKey = "ai_effort"
    static let defaultEffort: AIEffort = .low

    static var current: AIEffort {
        UserDefaults.standard.string(forKey: storageKey).flatMap(AIEffort.init) ?? defaultEffort
    }

    var id: String { rawValue }

    var title: String {
        switch self {
        case .low: return "Low"
        case .medium: return "Medium"
        case .high: return "High"
        }
    }

    var subtitle: String {
        switch self {
        case .low: return "Quickest answers"
        case .medium: return "Thinks it through"
        case .high: return "Thinks hardest; can take a few minutes"
        }
    }

    /// Gemini thinkingBudget, in tokens (main.py EFFORT_THINKING_BUDGET).
    var thinkingBudget: Int {
        switch self {
        case .low: return 512
        case .medium: return 4096
        case .high: return 16384
        }
    }

    /// How long the app waits for an answer. Covers the server's worst case at
    /// this effort (retries plus its slowest allowed attempt) plus speech;
    /// test_main.py checks this against the server's timeouts.
    var requestTimeout: TimeInterval {
        switch self {
        case .low: return 80
        case .medium: return 155
        case .high: return 275
        }
    }
}
