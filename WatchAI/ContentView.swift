import PhotosUI
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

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
    /// May be empty when photos are sent on their own.
    let text: String
    let images: [UIImage]
}

/// A photo waiting in the composer. Its own id keeps removal and animation
/// tied to the right tile however the list changes.
struct PhotoAttachment: Identifiable {
    let id = UUID()
    let image: UIImage
}

/// The message now being answered, kept whole so it can go back into the
/// composer if the user stops it or it fails.
struct InFlightMessage {
    /// Its bubble, for typed messages (a spoken one has none until answered).
    var bubbleID: UUID?
    var text: String
    var images: [UIImage]
}

struct ChatMessage: Identifiable {
    let id = UUID()
    let role: String // "user", "assistant", or "notice" (a note from the app)
    let text: String
    var audioURL: URL? = nil
    /// Thumbnails, not the uploaded photos: a conversation can hold many.
    var images: [UIImage] = []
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

    @State private var appState: AppState = .idle
    @State private var triggerStopHaptic = false
    @State private var conversationHistory: [ChatTurn] = []
    @State private var chatMessages: [ChatMessage] = []
    @State private var textInput = ""
    @State private var errorMessage: String?
    @State private var playingMessageID: UUID?
    @State private var photosPickerItems: [PhotosPickerItem] = []
    /// Photos to go with the next message, in the order they were added.
    @State private var attachments: [PhotoAttachment] = []
    /// Photos picked from the library that are still loading (iCloud ones
    /// can take a while). Sending waits for them.
    @State private var loadingPhotos = 0
    /// Bumped by New Conversation, so photos still loading then are dropped
    /// instead of landing in the new conversation's composer.
    @State private var conversationID = 0
    /// False for a personal OpenAI/Anthropic key, which ignores the menu.
    @State private var showModelMenu = true
    @State private var inFlight: InFlightMessage?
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
    #if DEBUG
    @MainActor private static var didSeedPaste = false
    #endif

    private var attachedImages: [UIImage] { attachments.map(\.image) }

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
            refreshModelMenu()
            #if DEBUG
            if ProcessInfo.processInfo.arguments.contains("-seedSampleChat"), chatMessages.isEmpty {
                chatMessages = ChatMessage.samples
            }
            // `-seedThinking` shows an answer in progress (nothing is sent).
            if ProcessInfo.processInfo.arguments.contains("-seedThinking") {
                requestStartedAt = Date().addingTimeInterval(-37)
                isRequestInFlight = true
            }
            // `-seedAttachments` fills the composer with sample photos.
            if ProcessInfo.processInfo.arguments.contains("-seedAttachments"), attachments.isEmpty {
                attachments = [.systemRed, .systemGreen, .systemBlue].map { PhotoAttachment(image: ChatMessage.swatch($0)) }
            }
            // `-seedPaste` copies 7 photos and pastes them, as Paste Photo does
            // (simulator only: it replaces the clipboard). Once per launch.
            if ProcessInfo.processInfo.arguments.contains("-seedPaste"), !Self.didSeedPaste {
                Self.didSeedPaste = true
                UIPasteboard.general.images = [UIColor.systemRed, .systemOrange, .systemYellow, .systemGreen,
                                               .systemBlue, .systemIndigo, .systemPurple].map { ChatMessage.swatch($0) }
                pastePhoto()
            }
            #endif
        }
        .onChange(of: serverURL) { _, _ in
            refreshModelMenu()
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
        .photosPicker(isPresented: $showPhotoLibrary, selection: $photosPickerItems,
                      maxSelectionCount: max(1, remainingPhotoSlots),
                      selectionBehavior: .ordered, matching: .images)
        .fullScreenCover(isPresented: $showCamera) {
            CameraPicker { image in attach(image) }
                .ignoresSafeArea()
        }
        .onChange(of: photosPickerItems) { _, items in
            guard !items.isEmpty else { return }
            photosPickerItems = []
            loadPickedPhotos(items)
        }
    }

    private func loadPickedPhotos(_ items: [PhotosPickerItem]) {
        loadPhotos(items.map { item in
            { @Sendable in (try? await item.loadTransferable(type: Data.self)).flatMap { downsampledPhoto($0) } }
        })
    }

    /// Loads photos (picked or pasted) at once, off the main thread, then adds
    /// them in their original order. Until then they hold their slots and
    /// sending waits, so a slow iCloud photo can't miss the message it was
    /// picked for.
    private func loadPhotos(_ loaders: [@Sendable () async -> UIImage?]) {
        guard !loaders.isEmpty else { return }
        loadingPhotos += loaders.count
        let conversation = conversationID
        Task { @MainActor in
            let loaded = await withTaskGroup(of: (Int, UIImage?).self) { group in
                for (index, load) in loaders.enumerated() {
                    group.addTask { (index, await load()) }
                }
                var images = [UIImage?](repeating: nil, count: loaders.count)
                for await (index, image) in group { images[index] = image }
                return images
            }
            loadingPhotos -= loaders.count
            guard conversation == conversationID else { return }
            loaded.compactMap { $0 }.forEach(attach)
            let failed = loaded.filter { $0 == nil }.count
            if failed > 0 {
                errorMessage = failed == 1 ? "Could not load a photo" : "Could not load \(failed) photos"
            }
        }
    }

    // MARK: - Model menu

    /// Refetches the server's key hash (as on every appearance, e.g. back from
    /// Settings) and then shows the menu only where it applies.
    private func refreshModelMenu() {
        showModelMenu = network.modelChoiceApplies
        network.fetchAccessKeyHash { _ in
            DispatchQueue.main.async { showModelMenu = network.modelChoiceApplies }
        }
    }

    /// Chip under the message field for the model and how hard it thinks,
    /// where other AI chat apps put it. Applies from the next question on, for
    /// this conversation only (see NetworkManager.model).
    private var modelMenu: some View {
        Menu {
            Picker("Model", selection: $network.model) {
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
                Picker("Effort", selection: $network.effort) {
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
                Text(network.model.title)
                    .fontWeight(.semibold)
                Text("· \(network.effort.title) effort")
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
            .accessibilityLabel("Model: \(network.model.title), \(network.effort.title) effort")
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
                if !attachments.isEmpty || loadingPhotos > 0 {
                    attachmentPreview
                }
                textInputBar
            }
        }
    }

    /// The photos waiting to be sent, each with its own remove button, as in
    /// other chat apps' composers.
    private var attachmentPreview: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Array(attachments.enumerated()), id: \.element.id) { index, attachment in
                    Image(uiImage: attachment.image)
                        .resizable()
                        .scaledToFill()
                        .frame(width: 56, height: 56)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .accessibilityLabel("Photo \(index + 1) of \(attachments.count)")
                        .overlay(alignment: .topTrailing) {
                            Button {
                                attachments.removeAll { $0.id == attachment.id }
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .symbolRenderingMode(.palette)
                                    .foregroundStyle(.white, .black.opacity(0.6))
                                    .font(.system(size: 18))
                            }
                            .offset(x: 6, y: -6)
                            .accessibilityLabel("Remove photo \(index + 1)")
                        }
                }
                ForEach(0..<loadingPhotos, id: \.self) { _ in
                    ProgressView()
                        .frame(width: 56, height: 56)
                        .background(RoundedRectangle(cornerRadius: 8).fill(Color(.systemGray6)))
                        .accessibilityLabel("Loading photo")
                }
                if remainingPhotoSlots == 0 {
                    Text("\(NetworkManager.maxPhotosPerMessage) photos max")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 14)
        }
    }

    private var recordingBar: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                Circle()
                    .fill(Color.red)
                    .frame(width: 10, height: 10)
                Text(attachedImages.isEmpty
                     ? "Listening... tap Submit when done"
                     : "Listening (with your \(attachedImages.count == 1 ? "photo" : "photos"))... tap Submit when done")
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
            if showModelMenu {
                modelMenu
                    .padding(.leading, 40)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var messageRow: some View {
        HStack(spacing: 10) {
            attachMenu

            PastableTextField(
                placeholder: attachedImages.isEmpty ? "Ask anything" : "Add a message (optional)",
                text: $textInput,
                onSubmit: sendTextMessage,
                onPastePhotos: pastePhotos
            )

            if canSendText {
                Button(action: sendTextMessage) {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 36))
                        .foregroundColor(.blue)
                }
            }
            // With photos attached and nothing typed, offer both: send sends
            // the photos on their own, the mic asks a spoken question about them.
            if textInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Button(action: startRecording) {
                    Image(systemName: "mic.circle.fill")
                        .font(.system(size: 36))
                        .foregroundColor(canRecord && loadingPhotos == 0 ? .blue : .gray)
                }
                .disabled(!canRecord || loadingPhotos > 0)
            }
        }
    }

    private var attachMenu: some View {
        Menu {
            Group {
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
            }
            .disabled(remainingPhotoSlots == 0)
        } label: {
            Image(systemName: attachedImages.isEmpty ? "camera.circle" : "camera.circle.fill")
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
        pastePhotos()
    }

    /// Several photos can be copied at once (Photos, Files); `image` gives
    /// only the first and `images` reads every one on the main thread, even
    /// with 40 copied. This reads just the data of as many as there's room
    /// for, and decodes them off the main thread like picked photos.
    /// (`itemProviders` would avoid even that, but its loads fail with
    /// "Cannot load representation of type public.png" for pasteboard items.)
    private func pastePhotos() {
        let pasteboard = UIPasteboard.general
        let imageTypes = UIPasteboard.typeListImage.compactMap { $0 as? String }
        let items = pasteboard.itemSet(withPasteboardTypes: imageTypes) ?? IndexSet()
        guard !items.isEmpty else {
            errorMessage = "Couldn't read the photo on the clipboard"
            return
        }
        let room = remainingPhotoSlots
        let left = items.count - min(room, items.count)
        if left > 0 {
            errorMessage = "Up to \(NetworkManager.maxPhotosPerMessage) photos per message; "
                + (left == 1 ? "1 photo wasn't added" : "\(left) photos weren't added")
        }
        let photos: [Data?] = items.prefix(room).map { index in
            let item = IndexSet(integer: index)
            let types = (pasteboard.types(forItemSet: item)?.first ?? []).filter(imageTypes.contains)
            return types.lazy.compactMap { pasteboard.data(forPasteboardType: $0, inItemSet: item)?.first }.first
        }
        loadPhotos(photos.map { data in { @Sendable in data.flatMap { downsampledPhoto($0) } } })
    }

    private var remainingPhotoSlots: Int {
        max(0, NetworkManager.maxPhotosPerMessage - attachments.count - loadingPhotos)
    }

    /// Stores the photo already downscaled: a full camera frame is ~48 MB
    /// decoded, and every chat bubble keeps its images.
    private func attach(_ image: UIImage) {
        guard remainingPhotoSlots > 0 else {
            errorMessage = "Up to \(NetworkManager.maxPhotosPerMessage) photos per message"
            return
        }
        attachments.append(PhotoAttachment(image: downscaled(image)))
    }

    /// Typing and sending stay available while an answer is on its way; the
    /// new question is queued behind it.
    private var canSendText: Bool {
        (!textInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachments.isEmpty)
            && appState != .recording && loadingPhotos == 0
    }

    // MARK: - Chat bubble

    private func chatBubble(_ message: ChatMessage) -> some View {
        HStack {
            if message.role == "user" { Spacer(minLength: 60) }

            VStack(alignment: message.role == "user" ? .trailing : .leading, spacing: 4) {
                if !message.images.isEmpty {
                    photoStack(message.images, size: 220)
                }
                if message.role == "notice" {
                    Text(message.text)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } else if !message.text.isEmpty {  // photos can be sent without a message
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
                }

                if message.role == "assistant" {
                    answerFooter(message)
                }
            }

            if message.role == "assistant" { Spacer(minLength: 60) }
        }
        .padding(.horizontal, 16)
        .id(message.id)
    }

    /// One photo at full bubble width; several as a two-column grid of
    /// square crops, the way Messages shows a batch.
    @ViewBuilder
    private func photoStack(_ images: [UIImage], size: CGFloat) -> some View {
        if images.count == 1, let image = images.first {
            Image(uiImage: image)
                .resizable()
                .scaledToFit()
                // Clip before the frame, so the corners follow the photo,
                // not the square it is fitted into.
                .clipShape(RoundedRectangle(cornerRadius: 16))
                // Photos are only ever the user's, so they sit on the right.
                .frame(maxWidth: size, maxHeight: size, alignment: .trailing)
                .accessibilityLabel("Photo")
        } else {
            let side = (size - 4) / 2
            LazyVGrid(columns: [GridItem(.fixed(side), spacing: 4), GridItem(.fixed(side), spacing: 4)], spacing: 4) {
                ForEach(Array(images.enumerated()), id: \.offset) { index, image in
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFill()
                        .frame(width: side, height: side)
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                        .accessibilityLabel("Photo \(index + 1) of \(images.count)")
                }
            }
            .frame(width: size)
        }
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
                if !item.images.isEmpty {
                    photoStack(item.images, size: 120)
                }
                if !item.text.isEmpty {
                    Text(item.text)
                        .font(.body)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(RoundedRectangle(cornerRadius: 16).fill(Color.blue))
                        .foregroundColor(.white)
                }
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
            // A slow model at high effort can take minutes; Stop gives the
            // conversation back (and the message, to resend some other way).
            Button(action: stopAnswer) {
                Label("Stop", systemImage: "stop.circle.fill")
                    .font(.subheadline)
            }
            .accessibilityLabel("Stop waiting for the answer")
            Spacer(minLength: 20)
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

        // Photos attached before speaking go with the spoken question.
        let photos = attachedImages
        let jpegs = photos.compactMap(jpegForUpload)
        guard jpegs.count == photos.count else {
            errorMessage = "Could not read photo"
            appState = .error
            return
        }
        attachments = []
        inFlight = InFlightMessage(bubbleID: nil, text: "", images: photos)

        appState = .idle
        isRequestInFlight = true
        let askedAt = Date()
        requestStartedAt = askedAt
        triggerStopHaptic.toggle()

        let request = nextRequestID()
        network.uploadRecording(fileURL: fileURL, imagesData: jpegs, history: conversationHistory) { result in
            guard request == requestID else { return }
            switch result {
            case .success(let response):
                let q = response.questionText
                let a = response.text
                if !q.isEmpty || !photos.isEmpty {
                    chatMessages.append(ChatMessage(role: "user", text: q, images: photos.map(thumbnail), date: askedAt))
                }
                if !a.isEmpty {
                    chatMessages.append(ChatMessage(role: "assistant", text: a, audioURL: response.audioURL,
                                                    responseTime: Date().timeIntervalSince(askedAt)))
                    appendHistory(ChatTurn(question: historyQuestion(q, photoCount: photos.count), answer: a,
                                           photos: historyPhotos(photos)))
                }
                playingMessageID = chatMessages.last?.id
                appState = .playing
                player.play(url: response.audioURL)
                finishRequest()
            case .failure(let error):
                // Keep the photos so the user can just try again.
                restoreUnanswered()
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
        inFlight = nil
        if !pendingSends.isEmpty {
            send(pendingSends.removeFirst())
        } else {
            isRequestInFlight = false
        }
    }

    /// Most recent turns of context to send with each request. Bounds request
    /// size and cost; the server enforces its own cap too.
    private let maxHistoryTurns = 10

    private func appendHistory(_ turn: ChatTurn) {
        conversationHistory.append(turn)
        if conversationHistory.count > maxHistoryTurns {
            conversationHistory.removeFirst(conversationHistory.count - maxHistoryTurns)
        }
    }

    /// How a message with photos appears in the history text sent with later
    /// questions ("[2 photos] Which fits better?"). The most recent photos
    /// are resent alongside (historyPhotos, NetworkManager.historyPayload).
    private func historyQuestion(_ text: String, photoCount: Int) -> String {
        guard photoCount > 0 else { return text }
        let tag = photoCount == 1 ? "[Photo]" : "[\(photoCount) photos]"
        return text.isEmpty ? tag : "\(tag) \(text)"
    }

    /// Small copies of a message's photos kept with the history, so later
    /// questions can still see them (the most recent are resent).
    private func historyPhotos(_ images: [UIImage]) -> [Data] {
        images.compactMap { jpeg(downscaled($0, maxDimension: 768), maxBytes: NetworkManager.maxHistoryPhotoBytes) }
    }

    /// Bubble-sized copy: 220pt at 3x.
    private func thumbnail(_ image: UIImage) -> UIImage {
        downscaled(image, maxDimension: 660)
    }

    /// Stops waiting for the current answer. The request's reply is dropped
    /// when it comes (the server still finishes it), and the next queued
    /// message goes.
    private func stopAnswer() {
        guard isRequestInFlight else { return }
        requestID += 1
        restoreUnanswered()
        finishRequest()
    }

    /// Puts a message that got no answer (stopped or failed) back in the
    /// composer, so it can be resent as is or after picking a faster model,
    /// and takes its bubble out so resending doesn't show it twice. If the
    /// user has already started typing something else, the composer is left
    /// alone and a note says the message wasn't answered.
    private func restoreUnanswered() {
        guard let message = inFlight else { return }
        guard textInput.isEmpty, attachments.isEmpty, loadingPhotos == 0 else {
            chatMessages.append(ChatMessage(role: "notice", text: message.bubbleID == nil
                ? "Your spoken question wasn't answered. Ask again to retry."
                : "Not answered. Send it again to retry."))
            return
        }
        if let id = message.bubbleID {
            chatMessages.removeAll { $0.id == id }
        }
        textInput = message.text
        attachments = message.images.map { PhotoAttachment(image: $0) }
    }

    private func sendTextMessage() {
        let text = textInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let images = attachedImages
        guard !text.isEmpty || !images.isEmpty, appState != .recording else { return }

        textInput = ""
        attachments = []
        errorMessage = nil
        // Photos with no text go as they are: the server (or BYOK) answers
        // them in the context of the conversation rather than being told to
        // describe them.
        let item = PendingSend(text: text, images: images)

        if isRequestInFlight {
            pendingSends.append(item)
        } else {
            send(item)
        }
    }

    private func send(_ item: PendingSend) {
        let askedAt = Date()
        let bubble = ChatMessage(role: "user", text: item.text, images: item.images.map(thumbnail), date: askedAt)
        chatMessages.append(bubble)
        inFlight = InFlightMessage(bubbleID: bubble.id, text: item.text, images: item.images)
        isRequestInFlight = true
        requestStartedAt = askedAt
        let request = nextRequestID()

        let handle: (Result<String, Error>) -> Void = { result in
            guard request == requestID else { return }
            switch result {
            case .success(let response):
                chatMessages.append(ChatMessage(role: "assistant", text: response,
                                                responseTime: Date().timeIntervalSince(askedAt)))
                appendHistory(ChatTurn(question: historyQuestion(item.text, photoCount: item.images.count),
                                       answer: response, photos: historyPhotos(item.images)))
            case .failure(let error):
                restoreUnanswered()
                errorMessage = error.localizedDescription
            }
            finishRequest()
        }

        if !item.images.isEmpty {
            let jpegs = item.images.compactMap(jpegForUpload)
            guard jpegs.count == item.images.count else {
                handle(.failure(PhotoError.unreadable)); return
            }
            network.sendImages(imagesData: jpegs, text: item.text, history: conversationHistory, completion: handle)
        } else {
            network.sendText(text: item.text, history: conversationHistory, completion: handle)
        }
    }

    private enum PhotoError: LocalizedError {
        case unreadable
        var errorDescription: String? { "Could not read photo" }
    }

    private func jpegForUpload(_ image: UIImage) -> Data? {
        jpeg(downscaled(image), maxBytes: NetworkManager.maxPhotoBytes)
    }

    /// JPEG at the best quality that fits in `maxBytes`, so five very detailed
    /// photos (foliage, documents) can't push a request past the server's
    /// size limit. Ordinary photos fit at the first quality.
    private func jpeg(_ image: UIImage, maxBytes: Int) -> Data? {
        for quality in [0.7, 0.55, 0.4, 0.3, 0.2] as [CGFloat] {
            guard let data = image.jpegData(compressionQuality: quality) else { return nil }
            if data.count <= maxBytes { return data }
        }
        // Still too big at the lowest quality: halve the size and try again.
        let largest = max(image.size.width, image.size.height)
        guard largest > 256 else { return image.jpegData(compressionQuality: 0.2) }
        return jpeg(downscaled(image, maxDimension: largest / 2), maxBytes: maxBytes)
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
        conversationID += 1  // and photos still loading
        pendingSends = []
        isRequestInFlight = false
        player.stop()
        _ = recorder.stopRecording()
        chatMessages = []
        conversationHistory = []
        textInput = ""
        attachments = []
        inFlight = nil
        errorMessage = nil
        playingMessageID = nil
        appState = .idle
        // A model picked for the last conversation doesn't carry over.
        network.model = .defaultModel
        network.effort = .defaultEffort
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
    /// A solid-colour stand-in photo for previews.
    static func swatch(_ color: UIColor) -> UIImage {
        UIGraphicsImageRenderer(size: CGSize(width: 300, height: 400)).image { ctx in
            color.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: 300, height: 400))
        }
    }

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
            ChatMessage(role: "user", text: "Which of these shirts fits better?",
                        images: [swatch(.systemOrange), swatch(.systemTeal), swatch(.systemPurple)], date: ago(5)),
            ChatMessage(role: "assistant", text: "The second one: the shoulders sit right and it isn't pulling across the chest.",
                        date: ago(4.9), responseTime: 41.2),
            ChatMessage(role: "user", text: "", images: [swatch(.systemPink)], date: ago(4)),
            ChatMessage(role: "assistant", text: "That's the back of the same shirt; the fit holds up there too.",
                        date: ago(3.9), responseTime: 8.3),
        ]
    }
}
#endif

#Preview {
    ContentView()
}

/// Decodes a photo straight to at most `maxPixels` on its longest side, the
/// upload size, without first decoding it at full resolution: a 48MP photo is
/// ~190 MB decoded, and five of them on the main thread froze the app.
nonisolated func downsampledPhoto(_ data: Data, maxPixels: Int = 1536) -> UIImage? {
    guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary)
    else { return nil }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,  // apply EXIF rotation
        kCGImageSourceShouldCacheImmediately: true,
        kCGImageSourceThumbnailMaxPixelSize: maxPixels,
    ]
    guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
    return UIImage(cgImage: image)
}
