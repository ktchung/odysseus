import AppKit
import WebKit

final class HybridLauncher: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate {
    private let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1120, height: 780),
                                  styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                  backing: .buffered, defer: false)
    private let web = WKWebView()
    private let control = Pipe()
    private var service: Process?
    private var home: URL?
    private var quitting = false
    private let log = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Logs/Odysseus/Hybrid.log")

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        let appMenu = NSMenu()
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = appMenu
        appMenu.addItem(withTitle: "Hide Odysseus", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(withTitle: "Quit Odysseus", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = NSMenu(title: "File")
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = file
        file.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        file.addItem(withTitle: "Reload", action: #selector(reload), keyEquivalent: "r").target = self
        let edit = NSMenu(title: "Edit")
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = edit
        for (title, action, key) in [("Undo", "undo:", "z"), ("Redo", "redo:", "Z"),
                                     ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                     ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: title, action: Selector(action), keyEquivalent: key)
        }
        NSApp.mainMenu = menu
        window.title = "Odysseus"
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 420, height: 360)
        window.center()
        window.setFrameAutosaveName("Odysseus")
        web.navigationDelegate = self
        web.uiDelegate = self
        showProgress("Starting Odysseus…")
        showWindow()
        do {
            try start()
        } catch {
            alert("Couldn’t start Odysseus", error.localizedDescription)
            NSApp.terminate(nil)
        }
    }

    private func showProgress(_ text: String) {
        let spinner = NSProgressIndicator()
        spinner.style = .spinning
        spinner.controlSize = .large
        spinner.sizeToFit()
        spinner.startAnimation(nil)
        let label = NSTextField(labelWithString: text)
        label.font = .preferredFont(forTextStyle: .headline)
        let stack = NSStackView(views: [spinner, label])
        stack.orientation = .vertical
        stack.spacing = 14
        let panel = NSView()
        panel.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.centerXAnchor.constraint(equalTo: panel.centerXAnchor).isActive = true
        stack.centerYAnchor.constraint(equalTo: panel.centerYAnchor).isActive = true
        window.contentView = panel
    }

    private func showWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return false
    }

    private func start() throws {
        guard let root = Bundle.main.object(forInfoDictionaryKey: "OdysseusRoot") as? String,
              root.hasPrefix("/") else { throw CocoaError(.fileReadCorruptFile) }
        try FileManager.default.createDirectory(at: log.deletingLastPathComponent(),
                                               withIntermediateDirectories: true,
                                               attributes: [.posixPermissions: 0o700])
        let fd = open(log.path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw CocoaError(.fileWriteUnknown) }
        let diagnostics = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        let output = Pipe()
        let child = Process()
        child.currentDirectoryURL = URL(fileURLWithPath: root)
        child.executableURL = URL(fileURLWithPath: "/bin/bash")
        child.arguments = ["start-macos-hybrid.sh", "--dock", "--no-open"]
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        child.environment = environment
        child.standardError = diagnostics
        child.standardInput = control
        child.standardOutput = output
        child.terminationHandler = { process in
            DispatchQueue.main.async { self.finished(process.terminationStatus) }
        }
        try child.run()
        service = child
        DispatchQueue.global().async {
            var line = Data()
            while line.count < 256 {
                let chunk = output.fileHandleForReading.availableData
                if chunk.isEmpty { break }
                line.append(chunk)
                if line.contains(10) { break }
            }
            let message = String(decoding: line.prefix(while: { $0 != 10 }), as: UTF8.self)
            DispatchQueue.main.async { self.ready(message) }
        }
    }

    private func ready(_ message: String) {
        guard !quitting, service != nil, message.hasPrefix("READY "),
              let url = URL(string: String(message.dropFirst(6))),
              url.scheme == "http", url.host == "127.0.0.1", url.port != nil else { return }
        home = url
        window.contentView = web
        window.makeFirstResponder(web)
        web.load(URLRequest(url: url))
    }

    @objc private func reload() {
        if web.url != nil { web.reload() }
        else if let home { web.load(URLRequest(url: home)) }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard service != nil else { return .terminateNow }
        if !quitting {
            quitting = true
            web.stopLoading()
            showProgress("Stopping Odysseus…")
            control.fileHandleForWriting.closeFile()
        }
        return .terminateLater
    }

    private func finished(_ status: Int32) {
        service = nil
        if status != 0 || (!quitting && home == nil) {
            alert(quitting ? "Shutdown failed" : "Odysseus stopped unexpectedly",
                  "See ~/Library/Logs/Odysseus/Hybrid.log for details.")
        }
        if quitting { NSApp.reply(toApplicationShouldTerminate: true) }
        else { NSApp.terminate(nil) }
    }

    private func alert(_ title: String, _ detail: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = detail
        alert.addButton(withTitle: "OK")
        if FileManager.default.fileExists(atPath: log.path) { alert.addButton(withTitle: "Show Log") }
        if alert.runModal() == .alertSecondButtonReturn {
            NSWorkspace.shared.activateFileViewerSelecting([log])
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard action.targetFrame?.isMainFrame != false, let url = action.request.url else {
            return decisionHandler(.allow)
        }
        if url.scheme == home?.scheme && url.host == home?.host && url.port == home?.port {
            if action.targetFrame == nil {
                webView.load(action.request)
                return decisionHandler(.cancel)
            }
            return decisionHandler(.allow)
        }
        if action.navigationType == .linkActivated, ["http", "https", "mailto"].contains(url.scheme) {
            NSWorkspace.shared.open(url)
        }
        decisionHandler(.cancel)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        guard !quitting, (error as NSError).code != NSURLErrorCancelled else { return }
        alert("Couldn’t load Odysseus", error.localizedDescription + " Press ⌘R to retry.")
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }
}

let app = NSApplication.shared
let launcher = HybridLauncher()
app.setActivationPolicy(.regular)
app.delegate = launcher
app.run()
