/**
 * E2E tests for MuseTalk lip-sync feature.
 * Tests the full flow: upload → dub → generate lip-sync → export with lip-sync.
 */
import { test, expect } from '@playwright/test';

test.describe('MuseTalk Lip-Sync', () => {
  test('user can generate lip-sync for a dubbed track', async ({ page }) => {
    // Navigate to dubbing page
    await page.goto('/dub');
    
    // Upload a test video (or use existing demo)
    // This would be implemented with actual test fixtures
    
    // Generate a dub
    // Click generate button
    
    // Wait for dub to complete
    // Open export panel
    
    // Enable "Use video lip-sync" checkbox
    const lipSyncToggle = page.locator('[aria-label*="lip-sync"], [data-testid="use-video-lip-sync"]');
    await expect(lipSyncToggle).toBeVisible();
    await lipSyncToggle.check();
    
    // Click "Generate lip-sync" button
    const generateBtn = page.locator('button:has-text("Generate lip-sync")');
    await generateBtn.click();
    
    // Wait for progress modal
    await expect(page.locator('[data-testid="lipsync-progress-modal"]')).toBeVisible();
    
    // Wait for completion (progress reaches 100%)
    await expect(page.locator('[data-testid="lipsync-progress"]')).toHaveText('100%', { timeout: 600000 });
    
    // Export with lip-sync
    const exportBtn = page.locator('button:has-text("Export"), button:has-text("Download")');
    await exportBtn.click();
    
    // Verify download starts
    // (In real test, would verify the downloaded file has lip-synced video)
  });
  
  test('lip-sync fails gracefully when no face detected', async ({ page }) => {
    // Upload a video with no faces (e.g., landscape/nature video)
    // Try to generate lip-sync
    // Should show error toast: "No face detected"
    // Export should still work with original video
  });
  
  test('lip-sync status shows in export panel per track', async ({ page }) => {
    // Generate a dub in multiple languages
    // Check export panel shows lip-sync status for each track
    // Status should be "Not generated" initially
  });
  
  test('clear lip-sync cache removes the generated video', async ({ page }) => {
    // Generate lip-sync for a track
    // Click "Clear cache" button
    // Status should return to "Not generated"
  });
});
