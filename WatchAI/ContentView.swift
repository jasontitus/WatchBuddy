import PhotosUI
import SwiftUI

/// What the mic/speaker is doing. Whether a request is in flight is tracked
/// separately (`isRequestInFlight`): typed questions can be answered while
/// audio plays, and Play/Stop must never end a request.
enum AppState {
    case idle
    case recording
    case playing
    case error
}

/// A question waiting for the one ahead of it to be answered.
struct PendingSend: Identifiable {
    let id = UUID()
    let text: String
    let image: UIImage?
}

struct ChatMessage: Identifiable {
    let id = UUID()
    let role: String // "user" or "assistant"
    let text: String
    var audioURL: URL? = nil
    var image: UIImage? = nil
    /// When the question was asked, or when the answer arrived.
    var date = Date()
    /// Answers only: seconds from sending the question to the answer arriving.
    var responseTime: TimeInterval? = nil
}

struct ContentView: View {
    @StateObject private var recorder = AudioRecorderManager()
    @StateObject private var player = AudioPlayerManager()
    @StateObject private var network = NetworkManager()

    @AppStorage("server_url") private var serverURL = "https://bell-elliptic-adella.ngrok-free.dev"
    @AppStorage("has_api_key") private var hasApiKey = false
    @AppStorage(AIModel.storageKey) private var aiModel: AIModel = AIModel.defaultModel
    @AppStorage(AIEffort.storageKey) private var aiEffort: AIEffort = AIEffort.defaultEffort

    @State private var appState: AppState = .idle
    @State private var triggerStopHaptic = false
    @State private var conversationHistory: [(question: String, answer: String)] = []
    @State private var chatMessages: [ChatMessage] = []
    @State private var textInput = ""
    @State private var errorMessage: String?
    @State private var playingMessageID: UUID?
    @State private var photosPickerItem: PhotosPickerItem?
    @State private var attachedImage: UIImage?
    @State private var showPhotoLibrary = false
    @State private var showCamera = false
    /// Questions sent while another is being answered; sent in order, each
    /// with the previous answers as context.
    @State private var pendingSends: [PendingSend] = []
    /// Bumped on every request and on New Conversation, so a reply to a
    /// conversation the user has since cleared is dropped.
    @State private var requestID = 0
    @State private var isRequestInFlight = false
    /// When the request now in flight was sent, for the live "Thinking" timer.
    @State private var requestStartedAt = Date()
    @Environment(\.scenePhase) private var scenePhase

    private var isConfigured: Bool {
        let hasServer = !serverURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return hasServer && hasApiKey
    }

    /// Mic is only offered when nothing else is using audio or the network.
    private var canRecord: Bool {
        !isRequestInFlight && (appState == .idle || appState == .error)
    }

    private var latestAudioMessageID: UUID? {
        chatMessages.last(where: { $0.role == "assistant" && $0.audioURL != nil })?.id
    }

    var body: some View {
        NavigationStack {
            if !isConfigured && appState == .idle {
                setupNeededView
            } else {
                chatView
            }
        }
    }

    // MARK: - Main chat view

    private var chatView: some View {
        VStack(spacing: 0) {
            // Chat messages
            ScrollViewReader { proxy in
                ScrollView {
                    if chatMessages.isEmpty && !isRequestInFlight && appState == .idle {
                        emptyStateView
                    } else {
                        LazyVStack(spacing: 12) {
                            ForEach(Array(chatMessages.enumerated()), id: \.element.id) { index, message in
                                if ChatTime.needsHeader(at: message.date,
                                                        previous: index > 0 ? chatMessages[index - 1].date : nil) {
                                    timeHeader(message.date)
                                }
                                chatBubble(message)
                            }
                            if isRequestInFlight {
                                thinkingIndicator
                            }
                            ForEach(pendingSends) { item in
                                queuedBubble(item)
                            }
                        }
                        .padding(.vertical, 12)
                    }
                }
                .onChange(of: chatMessages.count) { _, _ in
                    scrollToBottom(proxy)
                }
                .onChange(of: pendingSends.count) { _, _ in
                    scrollToBottom(proxy)
                }
                .onChange(of: isRequestInFlight) { _, inFlight in
                    if inFlight {
                        scrollToBottom(proxy)
                    }
                }
            }

            Divider()

            // Input bar
            inputBar
        }
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                NavigationLink(destination: SettingsView()) {
                    Image(systemName: "gear")
                }
            }
            ToolbarItem(placement: .topBarTrailing) {
                if !chatMessages.isEmpty {
                    Button(action: newConversation) {
                        Image(systemName: "plus.message")
                    }
                }
            }
        }
        .sensoryFeedback(.impact(weight: .medium), trigger: triggerStopHaptic)
        .onAppear {
            network.fetchAccessKeyHash()
            #if DEBUG
            if ProcessInfo.processInfo.arguments.contains("-seedSampleChat"), chatMessages.isEmpty {
                chatMessages = ChatMessage.samples
            }
            #endif
        }
        .onChange(of: serverURL) { _, _ in
            network.fetchAccessKeyHash()
        }
        .onChange(of: player.isPlaying) { _, playing in
            // Audio can finish while a typed question is still being answered,
            // so clear the play button regardless of appState.
            guard !playing else { return }
            playingMessageID = nil
            if appState == .playing {
                appState = .idle
            }
        }
        .onChange(of: player.lastError) { _, err in
            guard let err = err, playingMessageID != nil || appState == .playing else { return }
            errorMessage = err
            playingMessageID = nil
            if appState == .playing {
                appState = .error
            }
        }
        .onChange(of: recorder.lastError) { _, err in
            if let err = err, appState == .recording {
                errorMessage = err
                appState = .error
            }
        }
        .onChange(of: recorder.silenceDetected) { _, detected in
            if detected && appState == .recording {
                stopRecording()
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active && appState == .playing && !player.isPlaying {
                appState = .idle
                playingMessageID = nil
            }
        }
        .photosPicker(isPresented: $showPhotoLibrary, selection: $photosPickerItem, matching: .images)
        .fullScreenCover(isPresented: $showCamera) {
            CameraPicker { image in attach(image) }
                .ignoresSafeArea()
        }
        .onChange(of: photosPickerItem) { _, item in
            guard let item else { return }
            item.loadTransferable(type: Data.self) { result in
                DispatchQueue.main.async {
                    photosPickerItem = nil
                    if case .success(let data?) = result, let image = UIImage(data: data) {
                        attach(image)
                    } else {
                        errorMessage = "Could not load photo"
                    }
                }
            }
        }
    }

    // MARK: - Model menu

    /// Chip under the message field for the model and how hard it thinks,
    /// where other AI chat apps put it. Applies from the next question on.
    private var modelMenu: some View {
        Menu {
            Picker("Model", selection: $aiModel) {
                ForEach(AIModel.allCases) { model in
                    // Two Texts: the menu shows the second as a subtitle.
                    VStack {
                        Text(model.title)
                        Text(model.subtitle)
                    }
                    .tag(model)
                }
            }
            .pickerStyle(.inline)

            Section("Effort") {
                Picker("Effort", selection: $aiEffort) {
                    ForEach(AIEffort.allCases) { effort in
                        // Two Texts: the menu shows the second as a subtitle.
                        VStack {
                            Text(effort.title)
                            Text(effort.subtitle)
                        }
                        .tag(effort)
                    }
                }
                .pickerStyle(.inline)
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "sparkles")
                    .foregroundStyle(.blue)
                Text(aiModel.title)
                    .fontWeight(.semibold)
                Text("· \(aiEffort.title) effort")
                    .foregroundStyle(.secondary)
                Image(systemName: "chevron.down")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
            }
            .font(.footnote)
            .foregroundStyle(.primary)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Capsule().fill(Color(.systemGray6)))
            .contentShape(Capsule())
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Model: \(aiModel.title), \(aiEffort.title) effort")
            .accessibilityHint("Choose the model and how hard it thinks")
        }
    }

    // MARK: - Empty state

    private var emptyStateView: some View {
        VStack(spacing: 12) {
            Spacer()
            Image(systemName: "bubble.left.and.bubble.right")
                .font(.system(size: 48))
                .foregroundColor(.secondary.opacity(0.5))
            Text("Tap the mic to speak, type a message,\nor add a photo and ask about it")
                .multilineTextAlignment(.center)
                .font(.subheadline)
                .foregroundColor(.secondary)
            Spacer()
        }
        .frame(maxHeight: .infinity)
        .padding(.top, 80)
    }

    // MARK: - Input bar

    private var inputBar: some View {
        VStack(spacing: 0) {
            if let msg = errorMessage {
                HStack {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundColor(.red)
                        .font(.caption)
                    Text(msg)
                        .font(.caption)
                        .foregroundColor(.red)
                    Spacer()
                    Button("Dismiss") {
                        errorMessage = nil
                        if appState == .error { appState = .idle }
                    }
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 6)
                .background(Color.red.opacity(0.1))
            }

            if appState == .recording {
                recordingBar
            } else {
                if let attachedImage {
                    attachmentPreview(attachedImage)
                }
                textInputBar
            }
        }
    }

    private func attachmentPreview(_ image: UIImage) -> some View {
        HStack(spacing: 10) {
            Image(uiImage: image)
                .resizable()
                .scaledToFill()
                .frame(width: 44, height: 44)
                .clipShape(RoundedRectangle(cornerRadius: 8))
            Text("Type or speak a question about this photo")
                .font(.caption)
                .foregroundColor(.secondary)
            Spacer()
            Button(action: { attachedImage = nil }) {
                Image(systemName: "xmark.circle.fill")
                    .foregroundColor(.secondary)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
    }

    private var recordingBar: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                Circle()
                    .fill(Color.red)
                    .frame(width: 10, height: 10)
                Text(attachedImage == nil
                     ? "Listening... tap Submit when done"
                     : "Listening (with your photo)... tap Submit when done")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }

            Button(action: stopRecording) {
                Text("Submit")
                    .font(.title3.weight(.semibold))
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .frame(height: 54)
                    .background(
                        RoundedRectangle(cornerRadius: 14)
                            .fill(Color.blue)
                    )
            }
            .buttonStyle(.plain)

            Button(action: cancelAction) {
                Text("Cancel")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private var textInputBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            messageRow
            // Lined up under the message field (past the camera button).
            modelMenu
                .padding(.leading, 40)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var messageRow: some View {
        HStack(spacing: 10) {
            attachMenu

            PastableTextField(
                placeholder: attachedImage == nil ? "Ask anything" : "Ask about this photo",
                text: $textInput,
                onSubmit: sendTextMessage,
                onPasteImage: { attach($0) }
            )

            if canSendText {
                Button(action: sendTextMessage) {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 36))
                        .foregroundColor(.blue)
                }
            }
            // With a photo attached and nothing typed, offer both: send asks
            // "What's in this photo?", the mic asks a spoken question about it.
            if textInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Button(action: startRecording) {
                    Image(systemName: "mic.circle.fill")
                        .font(.system(size: 36))
                        .foregroundColor(canRecord ? .blue : .gray)
                }
                .disabled(!canRecord)
            }
        }
    }

    private var attachMenu: some View {
        Menu {
            if CameraPicker.isAvailable {
                Button { showCamera = true } label: {
                    Label("Take Photo", systemImage: "camera")
                }
            }
            Button { showPhotoLibrary = true } label: {
                Label("Choose from Library", systemImage: "photo.on.rectangle")
            }
            Button(action: pastePhoto) {
                Label("Paste Photo", systemImage: "doc.on.clipboard")
            }
        } label: {
            Image(systemName: attachedImage == nil ? "camera.circle" : "camera.circle.fill")
                .font(.system(size: 30))
                .foregroundColor(.blue)
        }
    }

    private func pastePhoto() {
        // Check the types first: reading the image itself triggers the
        // system "Allow Paste" prompt, which is pointless with no image.
        guard UIPasteboard.general.hasImages else {
            errorMessage = "No photo on the clipboard"
            return
        }
        if let image = UIPasteboard.general.image {
            attach(image)
        }
    }

    /// Stores the photo already downscaled: a full camera frame is ~48 MB
    /// decoded, and every chat bubble keeps its image.
    private func attach(_ image: UIImage) {
        attachedImage = downscaled(image)
    }

    /// Typing and sending stay available while an answer is on its way; the
    /// new question is queued behind it.
    private var canSendText: Bool {
        (!textInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || attachedImage != nil)
            && appState != .recording
    }

    // MARK: - Chat bubble

    private func chatBubble(_ message: ChatMessage) -> some View {
        HStack {
            if message.role == "user" { Spacer(minLength: 60) }

            VStack(alignment: message.role == "user" ? .trailing : .leading, spacing: 4) {
                if let image = message.image {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: 220, maxHeight: 220)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                }
                Text(message.text)
                    .font(.body)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(
                        RoundedRectangle(cornerRadius: 16)
                            .fill(message.role == "user" ? Color.blue : Color(.systemGray5))
                    )
                    .foregroundColor(message.role == "user" ? .white : .primary)

                if message.role == "assistant" {
                    answerFooter(message)
                }
            }

            if message.role == "assistant" { Spacer(minLength: 60) }
        }
        .padding(.horizontal, 16)
        .id(message.id)
    }

    /// Play (latest spoken answer only), then the answer's time and how long
    /// it took, in the quiet style chat apps use for message metadata.
    private func answerFooter(_ message: ChatMessage) -> some View {
        HStack(spacing: 10) {
            if let audioURL = message.audioURL, message.id == latestAudioMessageID {
                Button(action: { playAudio(url: audioURL, messageID: message.id) }) {
                    HStack(spacing: 4) {
                        Image(systemName: playingMessageID == message.id ? "stop.fill" : "play.fill")
                        Text(playingMessageID == message.id ? "Stop" : "Play")
                    }
                    .font(.caption)
                    .foregroundColor(.green)
                }
            }
            Text(footerText(message))
                .font(.caption2)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .accessibilityLabel(ChatTime.accessibilityFooter(date: message.date,
                                                                 responseTime: message.responseTime))
        }
        .padding(.horizontal, 4)
    }

    private func footerText(_ message: ChatMessage) -> String {
        let clock = ChatTime.time(message.date)
        guard let seconds = message.responseTime else { return clock }
        return "\(clock) · \(ChatTime.duration(seconds))"
    }

    /// Centered header starting each burst of conversation ("Today 8:32 AM").
    private func timeHeader(_ date: Date) -> some View {
        Text(ChatTime.header(for: date))
            .font(.caption2.weight(.medium))
            .foregroundStyle(.secondary)
            .frame(maxWidth: .infinity)
            .padding(.top, 4)
    }

    /// A question waiting its turn: shown faded until it is actually sent.
    private func queuedBubble(_ item: PendingSend) -> some View {
        HStack {
            Spacer(minLength: 60)
            VStack(alignment: .trailing, spacing: 4) {
                if let image = item.image {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: 120, maxHeight: 120)
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }
                Text(item.text)
                    .font(.body)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(RoundedRectangle(cornerRadius: 16).fill(Color.blue))
                    .foregroundColor(.white)
                Text("Queued")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            .opacity(0.55)
        }
        .padding(.horizontal, 16)
        .id(item.id)
    }

    // MARK: - Thinking indicator

    private var thinkingIndicator: some View {
        HStack {
            HStack(spacing: 6) {
                ProgressView()
                    .scaleEffect(0.8)
                // Counts up live so a slow answer reads as working, not stuck.
                TimelineView(.periodic(from: requestStartedAt, by: 1)) { context in
                    let elapsed = Int(context.date.timeIntervalSince(requestStartedAt))
                    Text(elapsed < 1 ? "Thinking..." : "Thinking... \(elapsed)s")
                        .font(.subheadline)
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(
                RoundedRectangle(cornerRadius: 16)
                    .fill(Color(.systemGray5))
            )
            Spacer(minLength: 60)
        }
        .padding(.horizontal, 16)
        .id("loading")
    }

    // MARK: - Setup needed

    private var setupNeededView: some View {
        VStack(spacing: 16) {
            Spacer()
            Image(systemName: "gear.badge")
                .font(.system(size: 48))
                .foregroundColor(.orange)
            Text("Setup Required")
                .font(.title3)
                .bold()
            Text("Set your server URL and API key in Settings to get started.")
                .font(.body)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 40)
            NavigationLink(destination: SettingsView()) {
                Text("Open Settings")
            }
            .buttonStyle(.borderedProminent)
            Spacer()
        }
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                NavigationLink(destination: SettingsView()) {
                    Image(systemName: "gear")
                }
            }
        }
    }

    // MARK: - Actions

    private func startRecording() {
        errorMessage = nil
        recorder.startRecording()
        appState = .recording
    }

    private func stopRecording() {
        guard let fileURL = recorder.stopRecording() else {
            errorMessage = "No recording found"
            appState = .error
            return
        }

        // A photo attached before speaking goes with the spoken question.
        let photo = attachedImage
        var jpegData: Data?
        if let photo {
            guard let data = jpegForUpload(photo) else {
                errorMessage = "Could not read photo"
                appState = .error
                return
            }
            jpegData = data
            attachedImage = nil
        }

        appState = .idle
        isRequestInFlight = true
        let askedAt = Date()
        requestStartedAt = askedAt
        triggerStopHaptic.toggle()

        let request = nextRequestID()
        network.uploadRecording(fileURL: fileURL, imageData: jpegData, history: conversationHistory) { result in
            guard request == requestID else { return }
            switch result {
            case .success(let response):
                let q = response.questionText
                let a = response.text
                if !q.isEmpty || photo != nil {
                    chatMessages.append(ChatMessage(role: "user", text: q.isEmpty ? "(photo)" : q, image: photo,
                                                    date: askedAt))
                }
                if !a.isEmpty {
                    chatMessages.append(ChatMessage(role: "assistant", text: a, audioURL: response.audioURL,
                                                    responseTime: Date().timeIntervalSince(askedAt)))
                    appendHistory(question: photo == nil ? q : "[Photo] \(q)", answer: a)
                }
                playingMessageID = chatMessages.last?.id
                appState = .playing
                player.play(url: response.audioURL)
                finishRequest()
            case .failure(let error):
                // Keep the photo so the user can just try again.
                if let photo, attachedImage == nil { attachedImage = photo }
                errorMessage = error.localizedDescription
                finishRequest()
            }
        }
    }

    private func nextRequestID() -> Int {
        requestID += 1
        return requestID
    }

    /// Starts the next queued question, if any. Leaves `appState` (audio)
    /// alone, and leaves any error from the request that just ended on screen.
    private func finishRequest() {
        if !pendingSends.isEmpty {
            send(pendingSends.removeFirst())
        } else {
            isRequestInFlight = false
        }
    }

    /// Most recent turns of context to send with each request. Bounds request
    /// size and cost; the server enforces its own cap too.
    private let maxHistoryTurns = 10

    private func appendHistory(question: String, answer: String) {
        conversationHistory.append((question: question, answer: answer))
        if conversationHistory.count > maxHistoryTurns {
            conversationHistory.removeFirst(conversationHistory.count - maxHistoryTurns)
        }
    }

    private func sendTextMessage() {
        let text = textInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let image = attachedImage
        guard !text.isEmpty || image != nil, appState != .recording else { return }

        textInput = ""
        attachedImage = nil
        errorMessage = nil
        let item = PendingSend(text: image != nil && text.isEmpty ? "What's in this photo?" : text, image: image)

        if isRequestInFlight {
            pendingSends.append(item)
        } else {
            send(item)
        }
    }

    private func send(_ item: PendingSend) {
        let askedAt = Date()
        chatMessages.append(ChatMessage(role: "user", text: item.text, image: item.image, date: askedAt))
        isRequestInFlight = true
        requestStartedAt = askedAt
        let request = nextRequestID()

        let handle: (Result<String, Error>) -> Void = { result in
            guard request == requestID else { return }
            switch result {
            case .success(let response):
                chatMessages.append(ChatMessage(role: "assistant", text: response,
                                                responseTime: Date().timeIntervalSince(askedAt)))
                // The photo itself isn't resent with later turns; the answer
                // text carries the context forward.
                appendHistory(question: item.image == nil ? item.text : "[Photo] \(item.text)", answer: response)
            case .failure(let error):
                errorMessage = error.localizedDescription
            }
            finishRequest()
        }

        if let image = item.image {
            guard let jpegData = jpegForUpload(image) else {
                handle(.failure(PhotoError.unreadable)); return
            }
            network.sendImage(imageData: jpegData, text: item.text, history: conversationHistory, completion: handle)
        } else {
            network.sendText(text: item.text, history: conversationHistory, completion: handle)
        }
    }

    private enum PhotoError: LocalizedError {
        case unreadable
        var errorDescription: String? { "Could not read photo" }
    }

    private func jpegForUpload(_ image: UIImage) -> Data? {
        downscaled(image).jpegData(compressionQuality: 0.7)
    }

    /// Cap the longest side so uploads stay small; Gemini doesn't benefit from
    /// full-resolution camera images.
    private func downscaled(_ image: UIImage, maxDimension: CGFloat = 1536) -> UIImage {
        let largest = max(image.size.width, image.size.height)
        guard largest > maxDimension else { return image }
        let scale = maxDimension / largest
        let newSize = CGSize(width: image.size.width * scale, height: image.size.height * scale)
        // Without scale = 1 the renderer uses the screen scale (3x), turning a
        // 1536-point target into a 4608-pixel upload.
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        return UIGraphicsImageRenderer(size: newSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: newSize))
        }
    }

    private func playAudio(url: URL, messageID: UUID) {
        // Switching the audio session to playback mid-recording would hide
        // the recording bar while the mic keeps running.
        guard appState != .recording else { return }
        if playingMessageID == messageID {
            player.stop()
            playingMessageID = nil
            appState = .idle
        } else {
            playingMessageID = messageID
            appState = .playing
            player.play(url: url)
        }
    }

    private func cancelAction() {
        player.stop()
        _ = recorder.stopRecording()
        playingMessageID = nil
        appState = .idle
    }

    private func newConversation() {
        requestID += 1  // drop replies still in flight
        pendingSends = []
        isRequestInFlight = false
        player.stop()
        _ = recorder.stopRecording()
        chatMessages = []
        conversationHistory = []
        textInput = ""
        attachedImage = nil
        errorMessage = nil
        playingMessageID = nil
        appState = .idle
    }

    private func scrollToBottom(_ proxy: ScrollViewProxy) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) {
            if let queued = pendingSends.last {
                withAnimation { proxy.scrollTo(queued.id, anchor: .bottom) }
            } else if isRequestInFlight {
                withAnimation { proxy.scrollTo("loading", anchor: .bottom) }
            } else if let last = chatMessages.last {
                withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
            }
        }
    }
}

#if DEBUG
extension ChatMessage {
    /// Launch with `-seedSampleChat` to see a populated conversation without a server.
    static var samples: [ChatMessage] {
        let now = Date()
        func ago(_ minutes: Double) -> Date { now.addingTimeInterval(-minutes * 60) }
        return [
            ChatMessage(role: "user", text: "What's the tallest mountain in Africa?", date: ago(26 * 60)),
            ChatMessage(role: "assistant", text: "Mount Kilimanjaro in Tanzania, at 5,895 meters.",
                        date: ago(26 * 60 - 0.05), responseTime: 2.8),
            ChatMessage(role: "user", text: "Why do onions make you cry?", date: ago(40)),
            ChatMessage(role: "assistant",
                        text: "Cutting an onion breaks its cells and releases an enzyme that turns its sulfur compounds into a gas. That gas reaches your eyes and forms a mild acid, so your tear glands flush it out.",
                        date: ago(39.9), responseTime: 3.4),
            ChatMessage(role: "user", text: "Does chilling them first help?", date: ago(38)),
            ChatMessage(role: "assistant", text: "Yes. Cold slows the enzyme, so less gas is released while you cut.",
                        date: ago(37.8), responseTime: 12.6),
        ]
    }
}
#endif

#Preview {
    ContentView()
}
