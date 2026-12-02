import Foundation

/// One question and its answer, sent as context with later questions.
struct ChatTurn {
    let question: String
    let answer: String
    /// Small JPEGs of the photos sent with the question. The most recent are
    /// resent with later questions (NetworkManager.maxHistoryPhotos), so
    /// "here's the front... here's the back, which fits better?" works.
    var photos: [Data] = []
}
