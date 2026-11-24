import SwiftUI
import WatchKit

enum AppState {
    case idle
    case recording
    case processing
    case playing
    case done
    case error
}

struct ContentView: View {
    @StateObject private var recorder = AudioRecorderManager()
    @StateObject private var player = AudioPlayerManager()
    @StateObject private var network = NetworkManager()
    @StateObject private var session = SessionManager()

    @AppStorage("server_url") private var serverURL = "https://bell-elliptic-adella.ngrok-free.dev"
    @AppStorage("has_api_key") private var hasApiKey = false

    @State private var appState: AppState = .idle
    @State private var responseURL: URL?
    @State private var responseText: String?
    @State private var questionText: String?
    @State private var conversationHistory: [(question: String, answer: String)] = []
    @State private var errorMessage: String?
    /// Bumped on every send and on cancel, so a reply to a request the user
    /// has since cancelled is dropped instead of taking over the screen.
    @State private var requestID = 0
    @Environment(\.scenePhase) private var scenePhase

    private var isConfigured: Bool {
        let hasServer = !serverURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return hasServer && hasApiKey
    }

    var body: some View {
        NavigationStack {
        VStack(spacing: 16) {
            if !isConfigured && appState == .idle {
                setupNeededView
            } else {
                switch appState {
                case .idle:
                    Spacer()
                    recordButton
                    typeButton("Type")
                    Spacer()

                case .recording:
                    Spacer()
                    stopButton
                    Text("Listening...")
                        .font(.footnote)
                        .foregroundColor(.gray)
                    cancelButton
                    Spacer()

                case .processing:
                    Spacer()
                    ProgressView()
                        .tint(.blue)
                    Text("Processing...")
                        .font(.footnote)
                        .foregroundColor(.gray)
                    cancelButton
                    Spacer()

                case .playing:
                    Spacer()
                    ProgressView()
                        .tint(.green)
                    Text("Playing...")
                        .font(.footnote)
                        .foregroundColor(.gray)
                    cancelButton
                    Spacer()

                case .done:
                    responseView

                case .error:
                    Spacer()
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.title2)
                        .foregroundColor(.red)
                    Text(errorMessage ?? "Something went wrong")
                        .font(.footnote)
                        .foregroundColor(.gray)
                        .multilineTextAlignment(.center)
                    if responseText != nil {
                        // Had a previous response — offer to go back to it
                        Button("Back") {
                            appState = .done
                        }
                        .font(.footnote)
                        .foregroundColor(.orange)
                    }
                    newRecordingButton
                    Spacer()
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                NavigationLink(destination: SettingsView()) {
                    Image(systemName: "gear")
                }
            }
        }
        .onAppear { network.fetchAccessKeyHash() }
        .onChange(of: serverURL) { _ in
            network.fetchAccessKeyHash()
        }
        .onChange(of: player.isPlaying) { playing in
            if !playing && appState == .playing {
                if let err = player.lastError {
                    errorMessage = err
                    appState = .error
                } else {
                    appState = .done
                }
                session.endSession()
            }
        }
        .onChange(of: player.lastError) { err in
            if let err = err, appState == .playing {
                errorMessage = err
                appState = .error
            }
        }
        .onChange(of: recorder.lastError) { err in
            if let err = err, appState == .recording || appState == .idle {
                errorMessage = err
                appState = .error
                session.endSession()
            }
        }
        .onChange(of: recorder.isRecording) { recording in
            // Handles async permission grant — recording starts after user approves mic
            if recording && appState == .idle {
                appState = .recording
            }
        }
        .onChange(of: scenePhase) { phase in
            if phase == .active && appState == .playing && !player.isPlaying {
                // Playback stopped while backgrounded
                if responseText != nil {
                    appState = .done
                } else {
                    appState = .idle
                }
            }
        }
        } // NavigationStack
    }

    // MARK: - Response view

    private var responseView: some View {
        ScrollView {
            VStack(spacing: 12) {
                if let text = responseText, !text.isEmpty {
                    Text(text)
                        .font(.body)
                        .multilineTextAlignment(.leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                HStack(spacing: 12) {
                    // Typed prompts get a text-only answer, so nothing to replay
                    if responseURL != nil {
                        Button(action: replayResponse) {
                            Image(systemName: "play.fill")
                                .font(.title3)
                                .foregroundColor(.white)
                                .frame(width: 44, height: 44)
                                .background(Circle().fill(Color.green))
                        }
                        .buttonStyle(.plain)
                    }

                    Button(action: continueConversation) {
                        Image(systemName: "text.bubble.fill")
                            .font(.title3)
                            .foregroundColor(.white)
                            .frame(width: 44, height: 44)
                            .background(Circle().fill(Color.orange))
                    }
                    .buttonStyle(.plain)

                    Button(action: newRecording) {
                        Image(systemName: "mic.fill")
                            .font(.title3)
                            .foregroundColor(.white)
                            .frame(width: 44, height: 44)
                            .background(Circle().fill(Color.blue))
                    }
                    .buttonStyle(.plain)
                }

                typeButton("Type reply")
            }
            .padding(.horizontal)
        }
    }

    // MARK: - Setup needed

    private var setupNeededView: some View {
        VStack(spacing: 8) {
            Image(systemName: "gear.badge")
                .font(.title2)
                .foregroundColor(.orange)
            Text("Setup Required")
                .font(.footnote)
                .bold()
            Text("Set your server URL and API key in Settings to get started.")
                .font(.caption2)
                .foregroundColor(.gray)
                .multilineTextAlignment(.center)
            NavigationLink(destination: SettingsView()) {
                Text("Open Settings")
                    .font(.footnote)
            }
            .buttonStyle(.borderedProminent)
        }
    }

    // MARK: - Buttons

    private var recordButton: some View {
        Button(action: startRecording) {
            Image(systemName: "mic.fill")
                .font(.system(size: 32))
                .foregroundColor(.white)
                .frame(width: 80, height: 80)
                .background(Circle().fill(Color.blue))
        }
        .buttonStyle(.plain)
    }

    /// Opens the system text input (keyboard, Scribble or dictation) and sends
    /// whatever comes back as a prompt.
    private func typeButton(_ title: String) -> some View {
        TextFieldLink(prompt: Text("Ask anything")) {
            Label(title, systemImage: "keyboard")
                .font(.footnote)
                .foregroundColor(.white)
                .padding(.horizontal, 14)
                .frame(minHeight: 36)
                .background(Capsule().fill(Color.gray.opacity(0.3)))
        } onSubmit: { text in
            sendTypedPrompt(text)
        }
        .buttonStyle(.plain)
    }

    private var stopButton: some View {
        Button(action: stopRecording) {
            Image(systemName: "stop.fill")
                .font(.system(size: 32))
                .foregroundColor(.white)
                .frame(width: 80, height: 80)
                .background(Circle().fill(Color.red))
        }
        .buttonStyle(.plain)
    }

    private var cancelButton: some View {
        Button("Cancel") {
            requestID += 1
            player.stop()
            _ = recorder.stopRecording()
            session.endSession()
            // Return to last completed response if we have one
            if responseText != nil {
                appState = .done
            } else {
                appState = .idle
            }
        }
        .font(.footnote)
        .foregroundColor(.red)
    }

    private var newRecordingButton: some View {
        Button("New Recording") {
            newRecording()
        }
        .font(.footnote)
        .foregroundColor(.blue)
    }

    // MARK: - Actions

    private func startRecording() {
        session.startSession()
        recorder.startRecording()
        if let error = recorder.lastError {
            errorMessage = error
            appState = .error
            session.endSession()
            return
        }
        if recorder.isRecording {
            appState = .recording
        }
        // If permission was undetermined, the recorder will update
        // isRecording or lastError asynchronously — handled by .onChange below
    }

    private func stopRecording() {
        guard let fileURL = recorder.stopRecording() else {
            appState = .error
            errorMessage = recorder.lastError ?? "No recording found"
            return
        }

        appState = .processing
        WKInterfaceDevice.current().play(.click)

        let request = requestID + 1
        requestID = request
        network.uploadRecording(fileURL: fileURL, history: conversationHistory) { result in
            guard request == requestID else { return }
            switch result {
            case .success(let response):
                responseURL = response.audioURL
                responseText = response.text
                questionText = response.questionText
                appState = .playing
                player.play(url: response.audioURL)
            case .failure(let error):
                errorMessage = error.localizedDescription
                appState = .error
                session.endSession()
            }
        }
    }

    private func sendTypedPrompt(_ input: String) {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }

        // The answer on screen stays put until the new one arrives, so Cancel
        // and a failed request both fall back to it.
        let history = historyWithCurrentTurn
        session.startSession()
        appState = .processing

        let request = requestID + 1
        requestID = request
        network.sendText(text: text, history: history) { result in
            guard request == requestID else { return }
            switch result {
            case .success(let response) where response.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty:
                errorMessage = "No answer came back. Try again."
                appState = .error
            case .success(let response):
                conversationHistory = history
                responseURL = nil
                responseText = response
                questionText = text
                appState = .done
                // No audio to announce the answer, so tap the wrist instead
                WKInterfaceDevice.current().play(.success)
            case .failure(let error):
                errorMessage = error.localizedDescription
                appState = .error
            }
            session.endSession()
        }
    }

    private func replayResponse() {
        guard let url = responseURL else { return }
        session.startSession()
        appState = .playing
        player.play(url: url)
    }

    /// Most recent turns of context to send with each request. Bounds latency,
    /// token cost, and request size; the server enforces its own cap too.
    private let maxHistoryTurns = 10

    /// Stored history plus the exchange currently on screen, which only joins
    /// the history once the user follows up on it.
    private var historyWithCurrentTurn: [(question: String, answer: String)] {
        var history = conversationHistory
        if let q = questionText, let a = responseText {
            history.append((question: q, answer: a))
            if history.count > maxHistoryTurns {
                history.removeFirst(history.count - maxHistoryTurns)
            }
        }
        return history
    }

    private func continueConversation() {
        conversationHistory = historyWithCurrentTurn
        player.stop()
        responseURL = nil
        responseText = nil
        questionText = nil
        startRecording()
    }

    private func newRecording() {
        player.stop()
        responseURL = nil
        responseText = nil
        questionText = nil
        conversationHistory = []
        appState = .idle
    }
}

#Preview {
    ContentView()
}
