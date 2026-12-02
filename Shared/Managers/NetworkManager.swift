import CommonCrypto
import Combine
import Foundation

struct VoiceResponse {
    let audioURL: URL
    let text: String
    let questionText: String
}

final class NetworkManager: NSObject, ObservableObject {

    /// Model and effort for this conversation, from the iPhone's model menu.
    /// Deliberately not saved: every conversation (and every iPad window, each
    /// with its own NetworkManager) starts on Fast, Low effort, so a slow model
    /// picked for one hard question doesn't stick to every later chat.
    @Published var model: AIModel = .defaultModel { didSet { storeChoice() } }
    @Published var effort: AIEffort = .defaultEffort { didSet { storeChoice() } }

    /// Requests are built in network callbacks (after the /health check), off
    /// the main thread, so they read this locked copy, not the @Published pair.
    private let choiceLock = NSLock()
    private var choiceSnapshot = LLMChoice(model: .defaultModel, effort: .defaultEffort)
    private func storeChoice() {
        let latest = LLMChoice(model: model, effort: effort)
        choiceLock.withLock { choiceSnapshot = latest }
    }
    private var currentChoice: LLMChoice { choiceLock.withLock { choiceSnapshot } }

    private let urlSession: URLSession = {
        let config = URLSessionConfiguration.default
        // The server sends nothing until the whole answer is ready: Gemini
        // (with search, thinking and up to 3 attempts on a 503) plus TTS for
        // voice. 30s cut off slow-but-healthy answers, and the timeout was then
        // retried as "transient", doubling the server's work.
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 120
        config.httpAdditionalHeaders = ["ngrok-skip-browser-warning": "true"]
        // A watch (and a phone in a pocket) drops off Wi-Fi constantly: wrist
        // down, Wi-Fi/cellular handoff, Bluetooth-proxied networking. Waiting a
        // moment for a usable interface beats failing the request instantly.
        config.waitsForConnectivity = true
        return URLSession(configuration: config)
    }()

    /// For medium/high effort answers, which can legitimately take up to
    /// `AIEffort.requestTimeout` (290s) after the upload: the session's
    /// resource timeout caps the whole task, upload included, so the 120s
    /// session above would cut them off. 420s leaves over two minutes for
    /// uploading 5 photos on a slow connection. Kept separate so an offline
    /// device still gives up on ordinary requests after 120s.
    private let longURLSession: URLSession = {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 420
        config.httpAdditionalHeaders = ["ngrok-skip-browser-warning": "true"]
        config.waitsForConnectivity = true
        return URLSession(configuration: config)
    }()

    /// A request's own `timeoutInterval` overrides the session's 60s idle
    /// timeout (checked: a 90s request survives a 75s wait in a 60s session),
    /// but not the session's resource timeout, so anything that may wait more
    /// than 100s goes to the long session (low effort, 95s, stays short).
    private func session(for request: URLRequest) -> URLSession {
        request.timeoutInterval > 100 ? longURLSession : urlSession
    }

    /// Photos per message; the server's MAX_IMAGES (tested).
    static let maxPhotosPerMessage = 5
    /// Largest JPEG for a photo being sent, and for an earlier photo resent
    /// with the history. With the counts above, a request stays under the
    /// server's MAX_BODY_BYTES even for very detailed photos (tested).
    static let maxPhotoBytes = 1_200_000
    static let maxHistoryPhotoBytes = 300_000
    /// Earlier photos resent with the history, most recent first; the
    /// server's MAX_HISTORY_IMAGES (tested).
    static let maxHistoryPhotos = 5

    /// Earlier turns as `context` messages, plus the most recent of their
    /// photos (up to maxHistoryPhotos) in message order. A user message that
    /// has photos here says how many with "images" (server: parse_history).
    private struct HistoryPayload {
        let messages: [[String: Any]]
        let photos: [Data]

        var contextJSON: String? {
            guard !messages.isEmpty,
                  let data = try? JSONSerialization.data(withJSONObject: messages) else { return nil }
            return String(data: data, encoding: .utf8)
        }

        /// The same history as Gemini `contents`, for BYOK.
        var geminiContents: [[String: Any]] {
            var remaining = photos[...]
            return messages.map { message in
                let count = message["images"] as? Int ?? 0
                var parts: [[String: Any]] = remaining.prefix(count).map {
                    ["inline_data": ["mime_type": "image/jpeg", "data": $0.base64EncodedString()]]
                }
                remaining = remaining.dropFirst(count)
                parts.append(["text": message["content"] as? String ?? ""])
                return ["role": (message["role"] as? String) == "assistant" ? "model" : "user", "parts": parts]
            }
        }
    }

    private static func historyPayload(_ history: [ChatTurn]) -> HistoryPayload {
        // Spend the photo budget from the newest turn backwards.
        var budget = maxHistoryPhotos
        var keep = [Int](repeating: 0, count: history.count)
        for index in history.indices.reversed() where budget > 0 {
            keep[index] = min(history[index].photos.count, budget)
            budget -= keep[index]
        }
        var messages: [[String: Any]] = []
        var photos: [Data] = []
        for (index, turn) in history.enumerated() {
            var question: [String: Any] = ["role": "user", "content": turn.question]
            if keep[index] > 0 {
                question["images"] = keep[index]
                photos += turn.photos.suffix(keep[index])
            }
            messages.append(question)
            messages.append(["role": "assistant", "content": turn.answer])
        }
        return HistoryPayload(messages: messages, photos: photos)
    }

    /// Extra attempts after the first one for a transient failure.
    private static let maxRetries = 2
    /// Delay before the first retry; doubles for each attempt after that.
    private static let initialBackoff: TimeInterval = 0.5
    /// Stop retrying once this long has passed since the first attempt, so a
    /// device that is genuinely offline fails instead of spinning for minutes
    /// (`waitsForConnectivity` lets a single attempt run to the resource
    /// timeout).
    private static let retryWindow: TimeInterval = 45

    private var serverURL: String {
        UserDefaults.standard.string(forKey: "server_url") ?? "https://bell-elliptic-adella.ngrok-free.dev"
    }

    private var aiProvider: String {
        UserDefaults.standard.string(forKey: "ai_provider") ?? "gemini"
    }

    private var apiKey: String {
        // Trim on read so keys saved with stray whitespace by older builds
        // still hash-match the server.
        (KeychainManager.load(key: "api_key") ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // Written from URLSession callback threads, read from callers on others.
    private let accessKeyHashLock = NSLock()
    private var _cachedAccessKeyHash: String?

    // Persisted per server URL: the hash decides trusted vs BYOK mode, and a
    // single failed /health must not silently flip a trusted-mode user into
    // BYOK (which would ship their server access key to an LLM provider).
    private var accessKeyHashDefaultsKey: String { "access_key_hash::\(serverURL)" }

    private var cachedAccessKeyHash: String? {
        get {
            accessKeyHashLock.lock(); defer { accessKeyHashLock.unlock() }
            if let hash = _cachedAccessKeyHash { return hash }
            let stored = UserDefaults.standard.string(forKey: accessKeyHashDefaultsKey)
            _cachedAccessKeyHash = stored
            return stored
        }
        set {
            accessKeyHashLock.lock(); defer { accessKeyHashLock.unlock() }
            _cachedAccessKeyHash = newValue
            if let newValue = newValue {
                UserDefaults.standard.set(newValue, forKey: accessKeyHashDefaultsKey)
            } else {
                UserDefaults.standard.removeObject(forKey: accessKeyHashDefaultsKey)
            }
        }
    }

    // Mirrors the server's VOICE_SYSTEM_PROMPT / TEXT_SYSTEM_PROMPT so BYOK
    // answers are as long as trusted-mode ones.
    private static let voicePrompt = "You are a helpful voice assistant on an Apple Watch and iPhone. Your reply is read aloud, so answer in 2-4 natural spoken sentences: enough to actually answer the question, never padded. Never use markdown, lists, or special formatting."
    private static let textPrompt = "You are a helpful assistant in a chat app on an iPhone and Apple Watch. Lead with the direct answer, then give the useful detail: usually one to three short paragraphs, longer only when the question genuinely needs it (step-by-step instructions, comparisons). Use plain text only: no markdown symbols such as ** or #. For a list, put each item on its own line starting with \"- \"."

    /// Model and effort for one request (AIChoice.swift), captured when the
    /// request is built, so a change applies from the next question on.
    private struct LLMChoice {
        let model: AIModel
        let effort: AIEffort

        var geminiURL: URL? {
            URL(string: "https://generativelanguage.googleapis.com/v1beta/models/\(model.rawValue):generateContent")
        }
        /// Same capped thinking budgets as the server: uncapped, Hydrogen
        /// thinks for up to ~27s and Carbon up to ~95s.
        var geminiGenerationConfig: [String: Any] {
            ["thinkingConfig": ["thinkingBudget": effort.thinkingBudget]]
        }
    }

    /// Stands in for the message when photos are sent with no text (the
    /// server's PHOTO_ONLY_PROMPT, tested): a photo sent on its own often
    /// continues the conversation, so don't just ask what's in it.
    static func photoOnlyPrompt(count: Int) -> String {
        let photos = count == 1 ? "a photo" : "\(count) photos"
        return "(The user sent \(photos) with no message. Respond in the context of the conversation so far: if they continue something already being discussed, answer with them in mind. With no such context, briefly say what you see and what stands out. Don't mention that there was no message.)"
    }

    private static func systemPrompt(voice: Bool) -> String {
        voice ? voicePrompt : textPrompt
    }

    // MARK: - Request execution

    private struct HTTPResult {
        let data: Data
        let response: HTTPURLResponse
    }

    /// Failures that mean "try again", not "this request is wrong".
    ///
    /// The server is normally reached through a tunnel (ngrok) that terminates
    /// TLS at its edge. That edge closes idle connections, and the watch/phone
    /// link flaps on its own. URLSession keeps dead connections in its pool, so
    /// the next request can fail its handshake (`-1200 secureConnectionFailed`,
    /// surfaced as "A TLS error caused the secure connection to fail") or lose
    /// the connection mid-flight (`-1005`) while the rest of the internet is
    /// perfectly fine.
    private static func isTransient(_ error: Error) -> Bool {
        guard let urlError = error as? URLError else { return false }
        switch urlError.code {
        case .secureConnectionFailed,
             .networkConnectionLost,
             .cannotConnectToHost,
             .cannotFindHost,
             .dnsLookupFailed,
             .timedOut,
             .badServerResponse,
             .zeroByteResource,
             .cannotLoadFromNetwork:
            return true
        default:
            // .notConnectedToInternet is deliberately absent: with
            // waitsForConnectivity the system already waited for a usable
            // interface, so retrying immediately only burns battery.
            return false
        }
    }

    /// 502/503/504 come from the tunnel edge while the app server behind it
    /// restarts; 408/429 are the server explicitly saying "come back".
    private static func isTransient(status: Int) -> Bool {
        status == 408 || status == 429 || (502...504).contains(status)
    }

    /// Runs a request, retrying transient failures with exponential backoff.
    /// The completion fires on a URLSession callback thread — callers hop to
    /// main themselves, as they did before.
    ///
    /// Every endpoint here is safe to repeat: a duplicated STT/LLM/TTS request
    /// only costs the server some work, and the client keeps one response.
    private func perform(_ request: URLRequest,
                         body: Data? = nil,
                         attemptsLeft: Int = NetworkManager.maxRetries,
                         backoff: TimeInterval = NetworkManager.initialBackoff,
                         startedAt: Date = Date(),
                         completion: @escaping (Result<HTTPResult, Error>) -> Void) {

        // Captured strongly on purpose: the closure only lives until the task
        // completes, and dropping it early would strand the caller's spinner.
        let handler: (Data?, URLResponse?, Error?) -> Void = { data, response, error in
            // Evaluated here, not before the request: an attempt that burned the
            // whole window has already used up the user's patience.
            let canRetry = attemptsLeft > 0 && Date().timeIntervalSince(startedAt) < NetworkManager.retryWindow

            if let error = error {
                guard canRetry, NetworkManager.isTransient(error) else {
                    completion(.failure(error)); return
                }
                self.scheduleRetry(request, body: body, attemptsLeft: attemptsLeft, backoff: backoff,
                                   startedAt: startedAt, newConnection: true,
                                   reason: error.localizedDescription, completion: completion)
                return
            }

            guard let http = response as? HTTPURLResponse else {
                completion(.failure(NetworkError.serverError(detail: "Invalid response"))); return
            }

            if canRetry, NetworkManager.isTransient(status: http.statusCode) {
                self.scheduleRetry(request, body: body, attemptsLeft: attemptsLeft, backoff: backoff,
                                   startedAt: startedAt, newConnection: false,
                                   reason: "HTTP \(http.statusCode)", completion: completion)
                return
            }

            completion(.success(HTTPResult(data: data ?? Data(), response: http)))
        }

        let task: URLSessionTask
        let session = session(for: request)
        if let body = body {
            task = session.uploadTask(with: request, from: body, completionHandler: handler)
        } else {
            task = session.dataTask(with: request, completionHandler: handler)
        }
        task.resume()
    }

    private func scheduleRetry(_ request: URLRequest,
                               body: Data?,
                               attemptsLeft: Int,
                               backoff: TimeInterval,
                               startedAt: Date,
                               newConnection: Bool,
                               reason: String,
                               completion: @escaping (Result<HTTPResult, Error>) -> Void) {
        let path = request.url?.path ?? "?"
        print("[Net] \(path) failed (\(reason)) — retry in \(String(format: "%.1f", backoff))s, \(attemptsLeft) left")

        let again = {
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + backoff) { [weak self] in
                guard let self = self else {
                    completion(.failure(NetworkError.serverError(detail: reason))); return
                }
                self.perform(request, body: body, attemptsLeft: attemptsLeft - 1,
                             backoff: backoff * 2, startedAt: startedAt, completion: completion)
            }
        }

        if newConnection {
            // Retrying on the same pooled connection would just fail the same
            // way. `flush` closes idle sockets so the retry opens a fresh
            // TCP/TLS connection.
            session(for: request).flush(completionHandler: again)
        } else {
            again()
        }
    }

    private static func isConnectionFailure(_ error: Error) -> Bool {
        guard let netError = error as? NetworkError, case .connectionFailed = netError else { return false }
        return true
    }

    /// Wraps whatever `perform` gave up on into a user-facing error.
    private static func networkFailure(_ error: Error) -> Error {
        if let known = error as? NetworkError { return known }
        return NetworkError.connectionFailed(reason: reason(for: error))
    }

    /// Turns a URLError into something a user can act on, instead of Apple's
    /// raw "A TLS error caused the secure connection to fail."
    private static func reason(for error: Error) -> String {
        guard let urlError = error as? URLError else { return error.localizedDescription }
        switch urlError.code {
        case .secureConnectionFailed,
             .serverCertificateUntrusted,
             .serverCertificateHasBadDate,
             .serverCertificateHasUnknownRoot,
             .serverCertificateNotYetValid:
            return "secure connection failed"
        case .networkConnectionLost: return "connection dropped"
        case .timedOut: return "timed out"
        case .notConnectedToInternet: return "no internet connection"
        case .cannotFindHost, .dnsLookupFailed: return "server address not found"
        case .cannotConnectToHost: return "server refused the connection"
        default: return urlError.localizedDescription
        }
    }

    /// Includes the server's own `{"error": "..."}` message when it sent one.
    private static func detail(for result: HTTPResult) -> String {
        let code = result.response.statusCode
        if let json = try? JSONSerialization.jsonObject(with: result.data) as? [String: Any],
           let message = json["error"] as? String, !message.isEmpty {
            return "HTTP \(code): \(message)"
        }
        return "HTTP \(code)"
    }

    /// Gemini, OpenAI and Anthropic all report failures the same way:
    /// `{"error": {"message": "..."}}`.
    private static func providerErrorDetail(_ result: HTTPResult) -> String? {
        if let json = try? JSONSerialization.jsonObject(with: result.data) as? [String: Any],
           let error = json["error"] as? [String: Any],
           let message = error["message"] as? String, !message.isEmpty {
            return message
        }
        return result.response.statusCode == 200 ? nil : "HTTP \(result.response.statusCode)"
    }

    // MARK: - Access key hash

    func fetchAccessKeyHash(completion: ((Bool) -> Void)? = nil) {
        guard let endpoint = URL(string: "\(serverURL)/health") else {
            completion?(false); return
        }

        var request = URLRequest(url: endpoint)
        request.cachePolicy = .reloadIgnoringLocalCacheData

        perform(request) { [weak self] result in
            guard case .success(let http) = result,
                  http.response.statusCode == 200,
                  let json = try? JSONSerialization.jsonObject(with: http.data) as? [String: Any],
                  let hash = json["access_key_hash"] as? String else {
                completion?(false); return
            }
            self?.cachedAccessKeyHash = hash
            completion?(true)
        }
    }

    /// Decides trusted vs BYOK before the first request — and refuses to guess.
    ///
    /// Without the server's hash we cannot tell a trusted access key from an
    /// LLM key. Guessing BYOK would send the access key to Gemini/OpenAI/
    /// Anthropic and surface a nonsense "AI error", so only proceed when the
    /// key is recognisably a provider key.
    private func resolveMode(key: String,
                             onFailure: @escaping (Error) -> Void,
                             proceed: @escaping () -> Void) {
        guard cachedAccessKeyHash == nil else { proceed(); return }

        fetchAccessKeyHash { ok in
            if ok || NetworkManager.looksLikeProviderKey(key) {
                proceed()
            } else {
                DispatchQueue.main.async {
                    onFailure(NetworkError.connectionFailed(reason: "no response from /health"))
                }
            }
        }
    }

    private static func looksLikeProviderKey(_ key: String) -> Bool {
        key.hasPrefix("sk-") || key.hasPrefix("AIza")
    }

    enum KeyMode {
        case noKey
        case serverKey
        case personalKey
        case serverUnreachable
    }

    /// Re-fetches the server hash and reports how the stored key will be
    /// used, so Settings can surface a mismatch instead of silently falling
    /// back to BYOK. Completion runs on the main queue.
    func checkKeyMode(completion: @escaping (KeyMode) -> Void) {
        let finish: (KeyMode) -> Void = { mode in
            DispatchQueue.main.async { completion(mode) }
        }
        guard !apiKey.isEmpty else { finish(.noKey); return }
        fetchAccessKeyHash { [weak self] fetched in
            guard let self else { return }
            if !fetched {
                finish(.serverUnreachable)
            } else {
                finish(self.isTrustedKey ? .serverKey : .personalKey)
            }
        }
    }

    /// Whether the model menu does anything. It picks Gemini models, which
    /// the server uses and so does a personal Gemini key; a personal OpenAI or
    /// Anthropic key ignores it. Until the server's key hash is known, assume
    /// it applies rather than hide it from a server-key user.
    var modelChoiceApplies: Bool {
        aiProvider == "gemini" || cachedAccessKeyHash == nil || isTrustedKey
    }

    private var isTrustedKey: Bool {
        guard let serverHash = cachedAccessKeyHash, !serverHash.isEmpty else { return false }
        let key = apiKey
        guard !key.isEmpty else { return false }
        return sha256(key) == serverHash
    }

    private func sha256(_ string: String) -> String {
        let data = Data(string.utf8)
        var hash = [UInt8](repeating: 0, count: Int(CC_SHA256_DIGEST_LENGTH))
        _ = data.withUnsafeBytes { CC_SHA256($0.baseAddress, CC_LONG(data.count), &hash) }
        return hash.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Public API

    /// Voice question, optionally about photos (JPEG data, already
    /// downscaled by the caller, in order).
    func uploadRecording(fileURL: URL, imagesData: [Data] = [], history: [ChatTurn] = [], completion: @escaping (Result<VoiceResponse, Error>) -> Void) {
        let key = apiKey
        guard !key.isEmpty else {
            completion(.failure(NetworkError.noAPIKey)); return
        }

        resolveMode(key: key, onFailure: { completion(.failure($0)) }) {
            if self.isTrustedKey {
                self.fullPipeline(fileURL: fileURL, imagesData: imagesData, history: history, completion: completion)
            } else if !imagesData.isEmpty && self.aiProvider != "gemini" {
                DispatchQueue.main.async {
                    completion(.failure(NetworkError.llmError(detail: "Photo questions need the Gemini provider (see Settings)")))
                }
            } else {
                self.splitPipeline(fileURL: fileURL, imagesData: imagesData, apiKey: key, history: history, completion: completion)
            }
        }
    }

    func sendText(text: String, history: [ChatTurn] = [], completion: @escaping (Result<String, Error>) -> Void) {
        let key = apiKey
        guard !key.isEmpty else {
            completion(.failure(NetworkError.noAPIKey)); return
        }

        resolveMode(key: key, onFailure: { completion(.failure($0)) }) {
            if self.isTrustedKey {
                self.textPipeline(text: text, history: history, completion: completion)
            } else {
                self.callLLM(text: text, provider: self.aiProvider, apiKey: key, history: history, voice: false, completion: completion)
            }
        }
    }

    /// Sends photos (JPEG data, already downscaled by the caller, in order)
    /// plus optional text. Trusted mode goes through the server; BYOK only
    /// works with Gemini — the other providers' vision APIs aren't wired up.
    func sendImages(imagesData: [Data], text: String, history: [ChatTurn] = [], completion: @escaping (Result<String, Error>) -> Void) {
        let key = apiKey
        guard !key.isEmpty else {
            completion(.failure(NetworkError.noAPIKey)); return
        }

        resolveMode(key: key, onFailure: { completion(.failure($0)) }) {
            if self.isTrustedKey {
                self.imagePipeline(imagesData: imagesData, text: text, history: history, completion: completion)
            } else if self.aiProvider == "gemini" {
                self.withContentRetry({ cb in
                    self.callGeminiImage(imagesData: imagesData, text: text, apiKey: key, history: history, voice: false, completion: cb)
                }, completion: completion)
            } else {
                DispatchQueue.main.async {
                    completion(.failure(NetworkError.llmError(detail: "Photo questions need the Gemini provider (see Settings)")))
                }
            }
        }
    }

    // MARK: - Text pipeline (trusted, server LLM)

    private func textPipeline(text: String, history: [ChatTurn], completion: @escaping (Result<String, Error>) -> Void) {
        guard let endpoint = URL(string: "\(serverURL)/v1/text") else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        let choice = currentChoice
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = choice.effort.requestTimeout

        var body: [String: Any] = ["text": text, "api_key": apiKey,
                                   "model": choice.model.rawValue, "effort": choice.effort.rawValue]

        let past = NetworkManager.historyPayload(history)
        if let context = past.contextJSON {
            body["context"] = context
        }
        if !past.photos.isEmpty {
            body["history_images"] = past.photos.map { $0.base64EncodedString() }
        }

        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        perform(request) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard http.response.statusCode == 200 else {
                        completion(.failure(NetworkError.serverError(detail: NetworkManager.detail(for: http)))); return
                    }
                    guard let json = try? JSONSerialization.jsonObject(with: http.data) as? [String: Any],
                          let responseText = json["response_text"] as? String else {
                        completion(.failure(NetworkError.serverError(detail: "Invalid response"))); return
                    }
                    completion(.success(responseText))
                }
            }
        }
    }

    // MARK: - Image pipeline (trusted, server LLM)

    private func imagePipeline(imagesData: [Data], text: String, history: [ChatTurn], completion: @escaping (Result<String, Error>) -> Void) {
        guard let endpoint = URL(string: "\(serverURL)/v1/image") else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        let choice = currentChoice
        let boundary = UUID().uuidString
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = choice.effort.requestTimeout

        var body = Data()
        body.appendFormField(boundary: boundary, name: "api_key", value: apiKey)
        body.appendFormField(boundary: boundary, name: "text", value: text)
        body.appendFormField(boundary: boundary, name: "model", value: choice.model.rawValue)
        body.appendFormField(boundary: boundary, name: "effort", value: choice.effort.rawValue)

        let past = NetworkManager.historyPayload(history)
        if let context = past.contextJSON {
            body.appendFormField(boundary: boundary, name: "context", value: context)
        }
        for (index, photo) in past.photos.enumerated() {
            body.appendFormFile(boundary: boundary, name: "history_image", filename: "earlier\(index + 1).jpg", contentType: "image/jpeg", data: photo)
        }

        for (index, imageData) in imagesData.enumerated() {
            body.appendFormFile(boundary: boundary, name: "file", filename: "photo\(index + 1).jpg", contentType: "image/jpeg", data: imageData)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        perform(request, body: body) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard http.response.statusCode == 200 else {
                        completion(.failure(NetworkError.serverError(detail: NetworkManager.detail(for: http)))); return
                    }
                    guard let json = try? JSONSerialization.jsonObject(with: http.data) as? [String: Any],
                          let responseText = json["response_text"] as? String else {
                        completion(.failure(NetworkError.serverError(detail: "Invalid response"))); return
                    }
                    completion(.success(responseText))
                }
            }
        }
    }

    // MARK: - Path 1: Full pipeline (trusted)

    private func fullPipeline(fileURL: URL, imagesData: [Data], history: [ChatTurn], completion: @escaping (Result<VoiceResponse, Error>) -> Void) {
        guard let endpoint = URL(string: "\(serverURL)/v1/chat") else {
            completion(.failure(NetworkError.invalidURL))
            return
        }

        let boundary = UUID().uuidString
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        guard let fileData = try? Data(contentsOf: fileURL) else {
            completion(.failure(NetworkError.fileReadFailed))
            return
        }

        let choice = currentChoice
        request.timeoutInterval = choice.effort.requestTimeout

        var body = Data()
        body.appendFormField(boundary: boundary, name: "api_key", value: apiKey)
        body.appendFormField(boundary: boundary, name: "model", value: choice.model.rawValue)
        body.appendFormField(boundary: boundary, name: "effort", value: choice.effort.rawValue)

        let past = NetworkManager.historyPayload(history)
        if let context = past.contextJSON {
            body.appendFormField(boundary: boundary, name: "context", value: context)
        }
        for (index, photo) in past.photos.enumerated() {
            body.appendFormFile(boundary: boundary, name: "history_image", filename: "earlier\(index + 1).jpg", contentType: "image/jpeg", data: photo)
        }

        body.appendFormFile(boundary: boundary, name: "file", filename: fileURL.lastPathComponent, contentType: "audio/mp4", data: fileData)
        for (index, imageData) in imagesData.enumerated() {
            body.appendFormFile(boundary: boundary, name: "image", filename: "photo\(index + 1).jpg", contentType: "image/jpeg", data: imageData)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        perform(request, body: body) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard http.response.statusCode == 200 else {
                        completion(.failure(NetworkError.serverError(detail: NetworkManager.detail(for: http)))); return
                    }
                    // The server returns an empty 200 body when STT produced no text
                    // (silence / unintelligible audio). Surface a friendly message
                    // instead of writing a 0-byte file that fails to play.
                    if http.data.isEmpty {
                        completion(.failure(NetworkError.emptyTranscription)); return
                    }
                    // Server percent-encodes these headers so non-ASCII text (em-dashes,
                    // accents, emoji) survives Latin-1 header transport intact.
                    let rawResponse = http.response.value(forHTTPHeaderField: "X-Response-Text") ?? ""
                    let rawQuestion = http.response.value(forHTTPHeaderField: "X-Question-Text") ?? ""
                    let responseText = rawResponse.removingPercentEncoding ?? rawResponse
                    let questionText = rawQuestion.removingPercentEncoding ?? rawQuestion
                    self.saveAndReturn(data: http.data, text: responseText, questionText: questionText, completion: completion)
                }
            }
        }
    }

    // MARK: - Path 2: Split pipeline (BYOK)

    private func splitPipeline(fileURL: URL, imagesData: [Data], apiKey: String, history: [ChatTurn], completion: @escaping (Result<VoiceResponse, Error>) -> Void) {
        callSTT(fileURL: fileURL) { [weak self] result in
            guard let self = self else { return }
            switch result {
            case .failure(let error):
                completion(.failure(error))
            case .success(let questionText):
                if questionText.trimmingCharacters(in: .whitespaces).isEmpty {
                    completion(.failure(NetworkError.emptyTranscription)); return
                }
                let answer: (@escaping (Result<String, Error>) -> Void) -> Void = { cb in
                    if !imagesData.isEmpty {
                        self.withContentRetry({ retryCB in
                            self.callGeminiImage(imagesData: imagesData, text: questionText, apiKey: apiKey, history: history, voice: true, completion: retryCB)
                        }, completion: cb)
                    } else {
                        self.callLLM(text: questionText, provider: self.aiProvider, apiKey: apiKey, history: history, voice: true, completion: cb)
                    }
                }
                answer { llmResult in
                    switch llmResult {
                    case .failure(let error):
                        completion(.failure(error))
                    case .success(let responseText):
                        self.callTTS(text: responseText) { ttsResult in
                            switch ttsResult {
                            case .failure(let error):
                                completion(.failure(error))
                            case .success(let audioURL):
                                completion(.success(VoiceResponse(audioURL: audioURL, text: responseText, questionText: questionText)))
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Server: STT

    private func callSTT(fileURL: URL, completion: @escaping (Result<String, Error>) -> Void) {
        guard let endpoint = URL(string: "\(serverURL)/v1/stt") else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        let boundary = UUID().uuidString
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        guard let fileData = try? Data(contentsOf: fileURL) else {
            completion(.failure(NetworkError.fileReadFailed)); return
        }

        var body = Data()
        body.appendFormFile(boundary: boundary, name: "file", filename: fileURL.lastPathComponent, contentType: "audio/mp4", data: fileData)
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)

        perform(request, body: body) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard http.response.statusCode == 200 else {
                        completion(.failure(NetworkError.serverError(detail: NetworkManager.detail(for: http)))); return
                    }
                    guard let json = try? JSONSerialization.jsonObject(with: http.data) as? [String: Any],
                          let text = json["text"] as? String else {
                        completion(.failure(NetworkError.serverError(detail: "Invalid response"))); return
                    }
                    completion(.success(text))
                }
            }
        }
    }

    // MARK: - Server: TTS

    private func callTTS(text: String, completion: @escaping (Result<URL, Error>) -> Void) {
        guard let endpoint = URL(string: "\(serverURL)/v1/tts") else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let body = try? JSONSerialization.data(withJSONObject: ["text": text])
        request.httpBody = body

        perform(request) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard http.response.statusCode == 200 else {
                        completion(.failure(NetworkError.serverError(detail: NetworkManager.detail(for: http)))); return
                    }
                    self.saveAudioAndReturn(data: http.data, completion: completion)
                }
            }
        }
    }

    // MARK: - Direct LLM calls (key stays on device)

    // One outer retry: `perform` already retries transient connection failures,
    // so this layer only covers content-level failures (a blocked or malformed
    // provider response) that a fresh request can still fix.
    private func callLLM(text: String, provider: String, apiKey: String, history: [ChatTurn] = [], voice: Bool, completion: @escaping (Result<String, Error>) -> Void) {
        withContentRetry({ cb in
            switch provider {
            case "openai":  self.callOpenAI(text: text, apiKey: apiKey, history: history, voice: voice, completion: cb)
            case "anthropic": self.callAnthropic(text: text, apiKey: apiKey, history: history, voice: voice, completion: cb)
            default:        self.callGemini(text: text, apiKey: apiKey, history: history, voice: voice, completion: cb)
            }
        }, completion: completion)
    }

    private func withContentRetry(retries: Int = 1,
                                  _ call: @escaping (@escaping (Result<String, Error>) -> Void) -> Void,
                                  completion: @escaping (Result<String, Error>) -> Void) {
        call { result in
            switch result {
            case .success:
                completion(result)
            case .failure(let error):
                // A connection failure means `perform` already exhausted its
                // retries; going around again would only double the wait.
                if retries > 0, !NetworkManager.isConnectionFailure(error) {
                    print("[LLM] Retry (\(retries) left) after error: \(error.localizedDescription)")
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
                        self.withContentRetry(retries: retries - 1, call, completion: completion)
                    }
                } else {
                    completion(.failure(error))
                }
            }
        }
    }

    private func callGemini(text: String, apiKey: String, history: [ChatTurn] = [], voice: Bool, completion: @escaping (Result<String, Error>) -> Void) {
        let choice = currentChoice
        guard let url = choice.geminiURL else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = choice.effort.requestTimeout
        // Key goes in a header, not the URL: query strings leak into URL caches,
        // proxy logs, and error metadata.
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")

        var contents = NetworkManager.historyPayload(history).geminiContents
        contents.append(["role": "user", "parts": [["text": text]]])

        let body: [String: Any] = [
            "system_instruction": ["parts": [["text": NetworkManager.systemPrompt(voice: voice)]]],
            "contents": contents,
            "generationConfig": choice.geminiGenerationConfig
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        perform(request) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard let responseText = NetworkManager.geminiText(http.data) else {
                        completion(.failure(NetworkError.llmError(detail: NetworkManager.providerErrorDetail(http)))); return
                    }
                    completion(.success(responseText.trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
        }
    }

    /// Joins every non-thought text part: longer answers can arrive split
    /// across parts, and reading only the first one truncated them.
    private static func geminiText(_ data: Data) -> String? {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let candidates = json["candidates"] as? [[String: Any]],
              let content = candidates.first?["content"] as? [String: Any],
              let parts = content["parts"] as? [[String: Any]] else { return nil }
        let texts = parts.compactMap { part -> String? in
            if part["thought"] as? Bool == true { return nil }
            return part["text"] as? String
        }
        return texts.isEmpty ? nil : texts.joined()
    }

    private func callGeminiImage(imagesData: [Data], text: String, apiKey: String, history: [ChatTurn] = [], voice: Bool, completion: @escaping (Result<String, Error>) -> Void) {
        let choice = currentChoice
        guard let url = choice.geminiURL else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = choice.effort.requestTimeout
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")

        var contents = NetworkManager.historyPayload(history).geminiContents
        var parts: [[String: Any]] = imagesData.map {
            ["inline_data": ["mime_type": "image/jpeg", "data": $0.base64EncodedString()]]
        }
        let message = text.trimmingCharacters(in: .whitespacesAndNewlines)
        parts.append(["text": message.isEmpty ? NetworkManager.photoOnlyPrompt(count: imagesData.count) : message])
        contents.append(["role": "user", "parts": parts])

        let body: [String: Any] = [
            "system_instruction": ["parts": [["text": NetworkManager.systemPrompt(voice: voice)]]],
            "contents": contents,
            "generationConfig": choice.geminiGenerationConfig
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        perform(request) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard let responseText = NetworkManager.geminiText(http.data) else {
                        completion(.failure(NetworkError.llmError(detail: NetworkManager.providerErrorDetail(http)))); return
                    }
                    completion(.success(responseText.trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
        }
    }

    private func callOpenAI(text: String, apiKey: String, history: [ChatTurn] = [], voice: Bool, completion: @escaping (Result<String, Error>) -> Void) {
        guard let url = URL(string: "https://api.openai.com/v1/chat/completions") else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")

        var messages: [[String: String]] = [["role": "system", "content": NetworkManager.systemPrompt(voice: voice)]]
        for turn in history {
            messages.append(["role": "user", "content": turn.question])
            messages.append(["role": "assistant", "content": turn.answer])
        }
        messages.append(["role": "user", "content": text])

        let body: [String: Any] = [
            "model": "gpt-4o-mini",
            "messages": messages
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        perform(request) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard let json = try? JSONSerialization.jsonObject(with: http.data) as? [String: Any],
                          let choices = json["choices"] as? [[String: Any]],
                          let message = choices.first?["message"] as? [String: Any],
                          let responseText = message["content"] as? String else {
                        completion(.failure(NetworkError.llmError(detail: NetworkManager.providerErrorDetail(http)))); return
                    }
                    completion(.success(responseText.trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
        }
    }

    private func callAnthropic(text: String, apiKey: String, history: [ChatTurn] = [], voice: Bool, completion: @escaping (Result<String, Error>) -> Void) {
        guard let url = URL(string: "https://api.anthropic.com/v1/messages") else {
            completion(.failure(NetworkError.invalidURL)); return
        }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(apiKey, forHTTPHeaderField: "x-api-key")
        request.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")

        var messages: [[String: String]] = []
        for turn in history {
            messages.append(["role": "user", "content": turn.question])
            messages.append(["role": "assistant", "content": turn.answer])
        }
        messages.append(["role": "user", "content": text])

        let body: [String: Any] = [
            "model": "claude-haiku-4-5-20251001",
            // 256 tokens truncated anything beyond a couple of sentences.
            "max_tokens": voice ? 400 : 1500,
            "system": NetworkManager.systemPrompt(voice: voice),
            "messages": messages
        ]
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)

        perform(request) { result in
            DispatchQueue.main.async {
                switch result {
                case .failure(let error):
                    completion(.failure(NetworkManager.networkFailure(error)))
                case .success(let http):
                    guard let json = try? JSONSerialization.jsonObject(with: http.data) as? [String: Any],
                          let content = json["content"] as? [[String: Any]],
                          let responseText = content.first?["text"] as? String else {
                        completion(.failure(NetworkError.llmError(detail: NetworkManager.providerErrorDetail(http)))); return
                    }
                    completion(.success(responseText.trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
        }
    }

    // MARK: - Helpers

    private func saveAndReturn(data: Data, text: String, questionText: String, completion: @escaping (Result<VoiceResponse, Error>) -> Void) {
        let documentsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let responseFile = documentsDir.appendingPathComponent("response.mp3")
        do {
            try data.write(to: responseFile)
            completion(.success(VoiceResponse(audioURL: responseFile, text: text, questionText: questionText)))
        } catch {
            completion(.failure(error))
        }
    }

    private func saveAudioAndReturn(data: Data, completion: @escaping (Result<URL, Error>) -> Void) {
        let documentsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
        let responseFile = documentsDir.appendingPathComponent("response.mp3")
        do {
            try data.write(to: responseFile)
            completion(.success(responseFile))
        } catch {
            completion(.failure(error))
        }
    }

    enum NetworkError: LocalizedError {
        case invalidURL
        case fileReadFailed
        case serverError(detail: String?)
        case connectionFailed(reason: String)
        case noAPIKey
        case emptyTranscription
        case llmError(detail: String?)

        var errorDescription: String? {
            switch self {
            case .invalidURL: return "Set your server URL in Settings"
            case .fileReadFailed: return "Could not read recording file"
            case .connectionFailed(let reason):
                // Every retry already failed by the time this surfaces. Kept
                // short: it has to fit a watch screen.
                return "Can't reach server (\(reason)). Check Wi-Fi and the server URL."
            case .serverError(let detail):
                if let detail = detail { return "Server error: \(detail)" }
                return "Could not reach server. Check your server URL in Settings."
            case .noAPIKey: return "Set your API key in Settings"
            case .emptyTranscription: return "Could not understand audio. Try speaking louder or closer."
            case .llmError(let detail):
                if let detail = detail { return "AI error: \(detail)" }
                return "AI provider returned an error. Check your API key in Settings."
            }
        }
    }
}

// MARK: - Data helpers for multipart form

extension Data {
    mutating func appendFormField(boundary: String, name: String, value: String) {
        append("--\(boundary)\r\n".data(using: .utf8)!)
        append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
        append("\(value)\r\n".data(using: .utf8)!)
    }

    mutating func appendFormFile(boundary: String, name: String, filename: String, contentType: String, data: Data) {
        append("--\(boundary)\r\n".data(using: .utf8)!)
        append("Content-Disposition: form-data; name=\"\(name)\"; filename=\"\(filename)\"\r\n".data(using: .utf8)!)
        append("Content-Type: \(contentType)\r\n\r\n".data(using: .utf8)!)
        append(data)
        append("\r\n".data(using: .utf8)!)
    }
}
