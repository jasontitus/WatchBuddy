import SwiftUI
import UIKit

/// The message field. A plain SwiftUI `TextField` can't accept images, so this
/// wraps a `UITextField` whose Paste menu item also appears when the clipboard
/// holds photos or screenshots, and calls `onPastePhotos` to read them.
struct PastableTextField: UIViewRepresentable {
    let placeholder: String
    @Binding var text: String
    var onSubmit: () -> Void
    var onPastePhotos: () -> Void

    func makeUIView(context: Context) -> ImagePastingTextField {
        let field = ImagePastingTextField()
        field.placeholder = placeholder
        field.borderStyle = .roundedRect
        field.returnKeyType = .send
        field.font = .preferredFont(forTextStyle: .body)
        field.adjustsFontForContentSizeCategory = true
        field.delegate = context.coordinator
        field.addTarget(context.coordinator, action: #selector(Coordinator.textChanged(_:)), for: .editingChanged)
        // Fill the row instead of sizing to the placeholder, but never grow
        // taller than one line (UITextField's default vertical hugging is
        // low, so SwiftUI would otherwise stretch it into any free space).
        field.setContentHuggingPriority(.defaultLow, for: .horizontal)
        field.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        field.setContentHuggingPriority(.required, for: .vertical)
        field.setContentCompressionResistancePriority(.required, for: .vertical)
        return field
    }

    /// Take the width offered, but only the field's own one-line height.
    func sizeThatFits(_ proposal: ProposedViewSize, uiView field: ImagePastingTextField, context: Context) -> CGSize? {
        let width = proposal.width ?? field.intrinsicContentSize.width
        let height = max(36, field.intrinsicContentSize.height)
        return CGSize(width: width, height: height)
    }

    func updateUIView(_ field: ImagePastingTextField, context: Context) {
        context.coordinator.parent = self
        if field.text != text { field.text = text }
        if field.placeholder != placeholder { field.placeholder = placeholder }
        field.onPastePhotos = onPastePhotos
    }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    final class Coordinator: NSObject, UITextFieldDelegate {
        var parent: PastableTextField

        init(_ parent: PastableTextField) { self.parent = parent }

        @objc func textChanged(_ field: UITextField) {
            parent.text = field.text ?? ""
        }

        func textFieldShouldReturn(_ textField: UITextField) -> Bool {
            parent.onSubmit()
            // Keep the keyboard up so the next question can be typed while
            // this one is being answered.
            return false
        }
    }
}

final class ImagePastingTextField: UITextField {
    var onPastePhotos: (() -> Void)?

    override func canPerformAction(_ action: Selector, withSender sender: Any?) -> Bool {
        // `hasImages` only inspects types, so it doesn't trigger the
        // "Allow Paste" prompt.
        if action == #selector(paste(_:)), UIPasteboard.general.hasImages {
            return true
        }
        return super.canPerformAction(action, withSender: sender)
    }

    override func paste(_ sender: Any?) {
        let pasteboard = UIPasteboard.general
        guard pasteboard.hasImages else {
            super.paste(sender)
            return
        }
        // Several photos copied together arrive as one paste; the receiver
        // reads as many as it has room for (`image` would give just the first).
        onPastePhotos?()
        // Text copied alongside the image (Notes, Messages) is pasted too, but
        // not the source URL Safari attaches to a copied image.
        if pasteboard.hasStrings && !pasteboard.hasURLs {
            super.paste(sender)
        }
    }
}
