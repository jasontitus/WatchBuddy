import Foundation

/// Timestamps and response times for the chat, following the usual chat-app
/// pattern: a centered time header starts each burst of conversation (rather
/// than a stamp on every bubble), and each answer carries a quiet footer with
/// its time and how long it took.
enum ChatTime {
    /// A new header appears after this long without messages, or on a new day.
    static let headerGap: TimeInterval = 15 * 60

    static func needsHeader(at date: Date, previous: Date?, calendar: Calendar = .current) -> Bool {
        guard let previous else { return true }
        return date.timeIntervalSince(previous) >= headerGap
            || !calendar.isDate(date, inSameDayAs: previous)
    }

    /// "Today 8:32 AM", "Yesterday 9:10 PM", "Monday 9:10 PM",
    /// "Nov 12 at 9:10 PM", or "Nov 12, 2025 at 9:10 PM".
    static func header(for date: Date, now: Date = Date(), calendar: Calendar = .current) -> String {
        let clock = time(date)
        if calendar.isDate(date, inSameDayAs: now) {
            return "Today \(clock)"
        }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) {
            return "Yesterday \(clock)"
        }
        let startOfToday = calendar.startOfDay(for: now)
        if let weekAgo = calendar.date(byAdding: .day, value: -6, to: startOfToday), date >= weekAgo {
            return "\(date.formatted(.dateTime.weekday(.wide))) \(clock)"
        }
        if calendar.component(.year, from: date) == calendar.component(.year, from: now) {
            return "\(date.formatted(.dateTime.month(.abbreviated).day())) at \(clock)"
        }
        return "\(date.formatted(.dateTime.month(.abbreviated).day().year())) at \(clock)"
    }

    static func time(_ date: Date) -> String {
        date.formatted(date: .omitted, time: .shortened)
    }

    /// "0.8s", "3.4s", "12s", "1m 5s".
    static func duration(_ seconds: TimeInterval) -> String {
        let tenths = (max(0, seconds) * 10).rounded() / 10
        if tenths < 10 { return String(format: "%.1fs", tenths) }
        let whole = Int(seconds.rounded())
        if whole < 60 { return "\(whole)s" }
        return "\(whole / 60)m \(whole % 60)s"
    }

    /// Spoken form for VoiceOver: "Answered at 8:32 AM in 3.4 seconds".
    static func accessibilityFooter(date: Date, responseTime: TimeInterval?) -> String {
        var label = "Answered at \(time(date))"
        if let responseTime {
            label += " in \(String(format: "%.1f", responseTime)) seconds"
        }
        return label
    }
}
