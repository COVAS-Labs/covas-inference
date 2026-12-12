#ifdef __APPLE__
#import <Cocoa/Cocoa.h>
#include <cstddef>

namespace covas_app {

void set_macos_app_icon(const unsigned char* png_bytes, std::size_t png_size) {
    if (!png_bytes || png_size == 0) return;
    @autoreleasepool {
        NSData* data = [NSData dataWithBytes:png_bytes length:png_size];
        NSImage* img = [[NSImage alloc] initWithData:data];
        if (img) {
            [[NSApplication sharedApplication] setApplicationIconImage:img];
        }
    }
}

} // namespace covas_app
#endif
